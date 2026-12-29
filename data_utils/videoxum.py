"""VideoXum dataset loader and V2V-SUM evaluation."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import torch
from scipy.stats import kendalltau, spearmanr
from torch.utils.data import DataLoader, Dataset


def _load_single_video(args):
    item, feat_dir = args
    vid = item["video_id"]
    feat_path = feat_dir / f"{vid}.npz"
    if not feat_path.is_file():
        raise FileNotFoundError(f"Missing VideoXum feature file: {feat_path}")
    arr = np.load(feat_path)["features"]  # (T, 768)
    vsum_oh = np.asarray(item["vsum_onehot"], dtype=np.float32)  # (10, T)
    if arr.shape[0] != vsum_oh.shape[1]:
        raise ValueError(f"Length mismatch for {vid}: feat={arr.shape[0]}, vsum_onehot={vsum_oh.shape[1]}")
    gtscore = vsum_oh.mean(axis=0).astype(np.float32)
    return vid, arr, gtscore, vsum_oh


class VideoXumDataset(Dataset):
    def __init__(self, data_root: Path, split: str = "train", preload_workers: int = 8):
        self.data_root = Path(data_root)
        self.split = str(split)
        ann_path = self.data_root / "annotations" / f"{self.split}_videoxum.json"
        feat_dir = self.data_root / "features"
        if not ann_path.is_file():
            raise FileNotFoundError(f"Missing VideoXum annotation file: {ann_path}")

        t0 = time.perf_counter()
        with ann_path.open("r", encoding="utf-8") as handle:
            items = json.load(handle)

        workers = max(1, int(preload_workers))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            loaded = list(ex.map(_load_single_video, [(it, feat_dir) for it in items]))

        self.video_ids = [x[0] for x in loaded]
        self.features = [x[1] for x in loaded]
        self.gtscores = [x[2] for x in loaded]
        self.vsum_onehots = [x[3] for x in loaded]
        print(
            f"[VideoXum] Loaded split={self.split} ({len(self.video_ids)} videos) in {time.perf_counter() - t0:.2f}s"
        )

    def __len__(self):
        return len(self.video_ids)

    def __getitem__(self, idx):
        feat = torch.from_numpy(self.features[idx].astype(np.float32, copy=False))
        feat = feat.unsqueeze(0).expand(3, -1, -1).unsqueeze(0)  # [1, 3, T, 768]
        gt = torch.from_numpy(self.gtscores[idx])
        return feat, gt, self.vsum_onehots[idx], self.video_ids[idx]


def _collate_single(batch):
    return batch[0]


def create_videoxum_loader(data_root: Path, split: str, shuffle: bool = False, preload_workers: int = 8):
    ds = VideoXumDataset(data_root=data_root, split=split, preload_workers=preload_workers)
    return DataLoader(ds, batch_size=1, shuffle=shuffle, collate_fn=_collate_single)


def compute_videoxum_metrics(scores, vsum_onehot, summary_ratio: float = 0.15):
    """Compute VideoXum top-15% V2V-SUM F1-avg/F1-max and Kendall's tau / Spearman's rho."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    oh = np.asarray(vsum_onehot, dtype=np.float64)
    t = scores.shape[0]
    if oh.shape[1] != t:
        raise ValueError(f"Score length {t} != vsum_onehot length {oh.shape[1]}")

    k = max(1, min(t, int(round(float(summary_ratio) * t))))
    top_idx = np.argsort(scores, kind="mergesort")[-k:]
    pred_bin = np.zeros(t, dtype=np.float64)
    pred_bin[top_idx] = 1.0

    inter = oh @ pred_bin
    pred_sum = float(pred_bin.sum())
    gt_sums = oh.sum(axis=1)
    prec = inter / (pred_sum + 1e-12)
    rec = inter / (gt_sums + 1e-12)
    f1s = 2.0 * prec * rec / (prec + rec + 1e-12)
    f1_avg = float(np.mean(f1s)) * 100.0
    f1_max = float(np.max(f1s)) * 100.0

    gt_mean = oh.mean(axis=0)
    if np.std(scores) < 1e-12 or np.std(gt_mean) < 1e-12:
        tau, rho = 0.0, 0.0
    else:
        t_val, _ = kendalltau(scores, gt_mean)
        r_val, _ = spearmanr(scores, gt_mean)
        tau = 0.0 if np.isnan(t_val) else float(t_val)
        rho = 0.0 if np.isnan(r_val) else float(r_val)

    return {
        "f1_avg": f1_avg,
        "f1_max": f1_max,
        "kendall_tau": tau,
        "spearman_rho": rho,
    }
