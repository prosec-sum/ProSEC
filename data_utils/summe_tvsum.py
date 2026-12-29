"""SumMe and TVSum 5-fold data loaders and rank-correlation evaluation."""
import csv
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.stats import kendalltau, rankdata, spearmanr
from torch.utils.data import DataLoader, Dataset

from .knapsack import knapsack_01


def load_splits(dataset: str, splits_dir: Path):
    split_file = Path(splits_dir) / f"{dataset}_splits.txt"
    if not split_file.is_file():
        raise FileNotFoundError(f"Missing split file: {split_file}")
    splits = []
    for line in split_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        _, _, train_str, test_str = line.split("/")
        train_videos = [v.strip() for v in train_str.split(",") if v.strip()]
        test_videos = [v.strip() for v in test_str.split(",") if v.strip()]
        splits.append((train_videos, test_videos))
    return splits


def load_tvsum_user_scores(data_dir: Path):
    """Load per-annotator frame importance curves from TVSum ydata-anno.tsv."""
    annot_path = Path(data_dir) / "ydata-anno.tsv"
    if not annot_path.is_file():
        raise FileNotFoundError(f"Missing TVSum annotation file: {annot_path}")
    with annot_path.open("r", encoding="utf-8") as handle:
        annot = list(csv.reader(handle, delimiter="\t"))
    annotation_lengths = list(Counter(np.array(annot)[:, 0]).values())
    user_scores = []
    for idx in range(1, 51):
        start = (idx - 1) * annotation_lengths[idx - 1]
        end = idx * annotation_lengths[idx - 1]
        per_video = []
        for row in annot[start:end]:
            scores = np.array([float(v) for v in row[2].split(",")], dtype=np.float64)
            scores = scores / scores.max(initial=-1)
            per_video.append(scores[::15])
        user_scores.append(per_video)
    return user_scores


def generate_summary(all_shot_bound, all_scores, all_nframes, all_positions, proportion: float = 0.15):
    """Convert frame importance predictions into 15%-budget binary shot summaries via 0-1 knapsack."""
    all_summaries = []
    for idx in range(len(all_scores)):
        shot_bound = all_shot_bound[idx]
        frame_init_scores = all_scores[idx]
        n_frames = int(all_nframes[idx])
        positions = np.asarray(all_positions[idx], dtype=np.int32)
        if positions[-1] != n_frames:
            positions = np.concatenate([positions, [n_frames]])

        frame_scores = np.zeros(n_frames, dtype=np.float32)
        for i in range(len(positions) - 1):
            left, right = positions[i], positions[i + 1]
            frame_scores[left:right] = 0.0 if i == len(frame_init_scores) else frame_init_scores[i]

        shot_imp_scores = []
        shot_lengths = []
        for shot in shot_bound:
            shot_lengths.append(int(shot[1] - shot[0] + 1))
            shot_imp_scores.append(float(frame_scores[shot[0] : shot[1] + 1].mean()))

        final_shot = shot_bound[-1]
        max_len = int((final_shot[1] + 1) * proportion)
        selected = knapsack_01(max_len, shot_lengths, shot_imp_scores)

        summary = np.zeros(int(final_shot[1]) + 1, dtype=np.int8)
        for shot_i in selected:
            summary[shot_bound[shot_i][0] : shot_bound[shot_i][1] + 1] = 1
        all_summaries.append(summary)
    return all_summaries


def compute_rank_correlation(pred_scores, videos, dataset: str, user_scores=None):
    """Compute Kendall's tau and Spearman's rho following Otani et al. (CVPR 2019)."""
    rho_list, tau_list = [], []
    if dataset == "SumMe":
        for pred, _ in zip(pred_scores, videos):
            gt_mean = np.mean(user_scores, axis=0)
            rho_list.append(spearmanr(pred, gt_mean)[0])
            tau_list.append(kendalltau(rankdata(pred), rankdata(gt_mean))[0])
    elif dataset == "TVSum":
        for pred, video in zip(pred_scores, videos):
            pred_list = np.squeeze(pred).tolist()
            video_idx = int(video.split("_")[-1]) - 1
            annot_rhos, annot_taus = [], []
            for gt_curve in user_scores[video_idx]:
                annot_rhos.append(spearmanr(pred_list, gt_curve)[0])
                annot_taus.append(kendalltau(rankdata(pred_list), rankdata(gt_curve))[0])
            rho_list.append(np.mean(annot_rhos))
            tau_list.append(np.mean(annot_taus))
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    return float(np.mean(rho_list)), float(np.mean(tau_list))


class SumMeTVSumDataset(Dataset):
    def __init__(self, features, gtscores, dataset_name: str, video_ids):
        self.features = features
        self.gtscores = gtscores
        self.dataset_name = dataset_name
        self.video_ids = list(video_ids)

    def __len__(self):
        return len(self.video_ids)

    def __getitem__(self, idx):
        feat = torch.from_numpy(self.features[idx]).float()
        feat = feat.unsqueeze(0).expand(3, -1, -1).unsqueeze(0)  # [1, 3, T, 1024]
        gt = torch.from_numpy(self.gtscores[idx]).float()
        return feat, gt, self.dataset_name, self.video_ids[idx]


def _collate_single(batch):
    return batch[0]


def _load_h5_subset(videos, h5_path: Path):
    features, gtscores = [], []
    with h5py.File(h5_path, "r") as hdf:
        for vid in videos:
            features.append(hdf[vid]["features"][()])
            gtscores.append(hdf[vid]["gtscore"][()])
    return features, gtscores


def create_summe_tvsum_loaders(dataset: str, data_dir: Path, splits_dir: Path):
    h5_path = Path(data_dir) / f"eccv16_dataset_{dataset.lower()}_google_pool5.h5"
    if not h5_path.is_file():
        raise FileNotFoundError(f"Missing {dataset} HDF5 file: {h5_path}")
    splits = load_splits(dataset, splits_dir)
    loaders = []
    for train_videos, test_videos in splits:
        tr_feat, tr_gt = _load_h5_subset(train_videos, h5_path)
        te_feat, te_gt = _load_h5_subset(test_videos, h5_path)
        tr_loader = DataLoader(
            SumMeTVSumDataset(tr_feat, tr_gt, dataset, train_videos),
            batch_size=1,
            shuffle=True,
            collate_fn=_collate_single,
        )
        te_loader = DataLoader(
            SumMeTVSumDataset(te_feat, te_gt, dataset, test_videos),
            batch_size=1,
            shuffle=False,
            collate_fn=_collate_single,
        )
        loaders.append((tr_loader, te_loader))
    return loaders
