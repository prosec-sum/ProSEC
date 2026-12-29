"""Mr. HiSum dataset loader and evaluation."""
import json
import math
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.stats import kendalltau, spearmanr
from torch.utils.data import DataLoader, Dataset


def resolve_mrhisum_paths(data_root: Path):
    """Locate Mr. HiSum feature HDF5, ground-truth HDF5, and split JSON under data_root."""
    root = Path(data_root)
    feat_h5 = root / "mrhisum_feat_visual_inceptionv3.h5"
    gt_h5 = root / "mrhisum_gt.h5"
    if not feat_h5.is_file():
        feat_h5 = root / "mr_hisum.h5"
        gt_h5 = feat_h5
    elif not gt_h5.is_file():
        gt_h5 = feat_h5

    split_json = root / "mrhisum_split.json"
    if not split_json.is_file():
        split_json = root / "mr_hisum_split.json"
    return feat_h5, gt_h5, split_json


def load_mrhisum_split_keys(split_path: Path, split: str):
    p = Path(split_path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing Mr. HiSum split file: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, list):
        data = data[0]
    for cand in (f"{split}_keys", split, f"{split}_videos"):
        if cand in data:
            return list(data[cand])
    raise KeyError(f"Split '{split}' not found in {p}; available keys: {list(data.keys())}")


class MrHiSumDataset(Dataset):
    def __init__(self, feat_h5_path: Path, split_path: Path, split: str = "train", gt_h5_path=None):
        self.feat_h5_path = Path(feat_h5_path)
        self.gt_h5_path = Path(feat_h5_path if gt_h5_path is None else gt_h5_path)
        if not self.feat_h5_path.is_file():
            raise FileNotFoundError(f"Missing Mr. HiSum feature HDF5 file: {self.feat_h5_path}")
        if not self.gt_h5_path.is_file():
            raise FileNotFoundError(f"Missing Mr. HiSum ground-truth HDF5 file: {self.gt_h5_path}")
        self.keys = load_mrhisum_split_keys(split_path, split)
        self._feat_hdf = None
        self._gt_hdf = None

    def _get_handles(self):
        if self._feat_hdf is None:
            self._feat_hdf = h5py.File(self.feat_h5_path, "r")
            self._gt_hdf = (
                self._feat_hdf
                if self.gt_h5_path == self.feat_h5_path
                else h5py.File(self.gt_h5_path, "r")
            )
        return self._feat_hdf, self._gt_hdf

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        vid = self.keys[idx]
        feat_hdf, gt_hdf = self._get_handles()

        f_obj = feat_hdf[vid]
        if isinstance(f_obj, h5py.Group):
            fk = "features" if "features" in f_obj else list(f_obj.keys())[0]
            feat_np = f_obj[fk][()].astype(np.float32, copy=False)
        else:
            feat_np = f_obj[()].astype(np.float32, copy=False)

        g_obj = gt_hdf[vid]
        if isinstance(g_obj, h5py.Group):
            gk = "gt_score" if "gt_score" in g_obj else "gtscore"
            gt_np = g_obj[gk][()].astype(np.float32, copy=False).reshape(-1)
        else:
            gt_np = g_obj[()].astype(np.float32, copy=False).reshape(-1)

        t = min(feat_np.shape[0], gt_np.shape[0])
        feat = torch.from_numpy(feat_np[:t]).unsqueeze(0).expand(3, -1, -1).unsqueeze(0)  # [1, 3, T, 1024]
        gt = torch.from_numpy(gt_np[:t])
        return feat, gt, vid


def _collate_single(batch):
    return batch[0]


def create_mrhisum_loader(feat_h5_path: Path, split_path: Path, split: str = "train", shuffle: bool = False, gt_h5_path=None):
    ds = MrHiSumDataset(feat_h5_path, split_path, split=split, gt_h5_path=gt_h5_path)
    return DataLoader(ds, batch_size=1, shuffle=shuffle, collate_fn=_collate_single)


def _average_precision_step(y_true, y_score):
    """Binary average precision."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = float(y_true.sum())
    if n_pos <= 0.0:
        return 0.0
    desc = np.argsort(-y_score, kind="mergesort")
    y_score = y_score[desc]
    y_true = y_true[desc]
    distinct = np.where(np.diff(y_score))[0]
    thresh_idx = np.r_[distinct, y_true.size - 1]
    tps = np.cumsum(y_true)[thresh_idx]
    fps = (1.0 + thresh_idx) - tps
    prec = tps / (tps + fps)
    rec = tps / n_pos
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec)) * 100.0


def _uniform_clip_scores(frame_scores, uniform_clip: int = 5):
    arr = np.asarray(frame_scores, dtype=np.float64).reshape(-1)
    if arr.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64)
    return np.asarray([float(arr[i : i + uniform_clip].mean()) for i in range(0, arr.shape[0], uniform_clip)], dtype=np.float64)


def _top_ratio_binary(seg_scores, ratio: float):
    n = len(seg_scores)
    k = (n // 2) if ratio == 0.50 else int(n * ratio)
    k = max(1, min(n, k))
    order = np.argsort(-seg_scores, kind="mergesort")
    sel = np.zeros(n, dtype=np.float64)
    sel[order[:k]] = 1.0
    return sel


def _knapsack_dp_fast(capacity, weights, values):
    cap = int(capacity)
    n = len(weights)
    if cap <= 0 or n == 0:
        return []
    dp = np.zeros((n + 1, cap + 1), dtype=np.float64)
    for i in range(1, n + 1):
        wi = int(weights[i - 1])
        vi = float(values[i - 1])
        prev = dp[i - 1]
        curr = prev.copy()
        if wi <= cap:
            curr[wi:] = np.maximum(curr[wi:], prev[: cap + 1 - wi] + vi)
        dp[i] = curr

    selected = []
    w = cap
    for i in range(n, 0, -1):
        if dp[i, w] != dp[i - 1, w]:
            selected.insert(0, i - 1)
            w -= int(weights[i - 1])
    return selected


def generate_mrhisum_summary(frame_scores, change_points, proportion: float = 0.15):
    scores = np.asarray(frame_scores, dtype=np.float32).reshape(-1)
    n_frames = len(scores)
    cps = np.asarray(change_points, dtype=np.int64)
    nfps = [max(0, int(cp[1]) - int(cp[0])) for cp in cps]
    seg_scores = []
    for cp in cps:
        s0 = max(0, min(n_frames - 1, int(cp[0])))
        s1 = max(s0 + 1, min(n_frames, int(cp[1]) + 1))
        seg_scores.append(float(scores[s0:s1].mean()))

    limits = int(math.floor(n_frames * float(proportion)))
    picks = set(_knapsack_dp_fast(limits, nfps, seg_scores))
    parts = [
        np.ones(nfps[i], dtype=np.int32) if i in picks else np.zeros(nfps[i], dtype=np.int32)
        for i in range(len(cps))
    ]
    return np.concatenate(parts) if parts else np.zeros(n_frames, dtype=np.int32)


def evaluate_mrhisum_f1(pred_summary, gt_summary):
    pred = (np.asarray(pred_summary).reshape(-1) > 0).astype(np.int32)
    gt = (np.asarray(gt_summary).reshape(-1) > 0).astype(np.int32)
    max_len = max(len(pred), len(gt))
    s_arr = np.zeros(max_len, dtype=np.int32)
    g_arr = np.zeros(max_len, dtype=np.int32)
    s_arr[: len(pred)] = pred
    g_arr[: len(gt)] = gt
    overlap = int((s_arr & g_arr).sum())
    prec = overlap / (float(s_arr.sum()) + 1e-8)
    rec = overlap / (float(g_arr.sum()) + 1e-8)
    if prec + rec == 0.0:
        return 0.0
    return float((2.0 * prec * rec * 100.0) / (prec + rec))


def compute_mrhisum_metrics(scores, gtscore, change_points=None, gt_summary=None, uniform_clip: int = 5):
    """Compute Mr. HiSum highlight detection (mAP50, mAP15) and summarization (tau, rho, F1) metrics."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    gt = np.asarray(gtscore, dtype=np.float64).reshape(-1)

    gt_seg = _uniform_clip_scores(gt, uniform_clip=uniform_clip)
    gt50 = _top_ratio_binary(gt_seg, 0.50)
    gt15 = _top_ratio_binary(gt_seg, 0.15)
    pr_seg = _uniform_clip_scores(scores, uniform_clip=uniform_clip)
    pr_shift = pr_seg - float(np.max(pr_seg)) if len(pr_seg) > 0 else pr_seg
    pr_exp = np.exp(pr_shift)
    pr_norm = pr_exp / (float(pr_exp.sum()) + 1e-7)

    map50 = _average_precision_step(gt50, pr_norm)
    map15 = _average_precision_step(gt15, pr_norm)

    if np.std(scores) < 1e-12 or np.std(gt) < 1e-12:
        tau, rho = 0.0, 0.0
    else:
        tv, _ = kendalltau(scores, gt)
        rv, _ = spearmanr(scores, gt)
        tau = 0.0 if np.isnan(tv) else float(tv)
        rho = 0.0 if np.isnan(rv) else float(rv)

    out = {"map50": map50, "map15": map15, "kendall_tau": tau, "spearman_rho": rho}
    if change_points is not None and gt_summary is not None:
        pred_sum = generate_mrhisum_summary(scores, change_points, proportion=0.15)
        out["f1_score"] = evaluate_mrhisum_f1(pred_sum, gt_summary)
    return out
