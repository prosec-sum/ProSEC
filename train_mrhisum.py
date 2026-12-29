"""Train ProSEC on Mr. HiSum."""
import argparse
import os
from pathlib import Path
import random
import tempfile
import time

import h5py
import numpy as np
import torch
from tqdm import tqdm

from data_utils import compute_mrhisum_metrics, create_mrhisum_loader
from data_utils.mrhisum import resolve_mrhisum_paths
from prosec import build_prosec


def set_seed(seed: int, device: str) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device != "cpu":
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def save_checkpoint_atomic(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    os.close(fd)
    try:
        torch.save(payload, tmp_name)
        os.replace(tmp_name, str(path))
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


@torch.no_grad()
def evaluate_mrhisum(model, loader, device: str, gt_h5_path: Path = None):
    model.eval()
    mse_crit = torch.nn.MSELoss()
    m50s, m15s, f1s, taus, rhos, losses = [], [], [], [], [], []
    gt_hdf = h5py.File(gt_h5_path, "r") if gt_h5_path is not None else None
    try:
        for feature, gtscore, vid in loader:
            feature = feature.to(device)
            gtscore = gtscore.to(device)
            out = model(feature)
            losses.append(float(mse_crit(out, gtscore).item()))
            cps, gt_sum = None, None
            if gt_hdf is not None and vid in gt_hdf:
                grp = gt_hdf[vid]
                if isinstance(grp, h5py.Group) and "change_points" in grp and "gt_summary" in grp:
                    cps = grp["change_points"][()]
                    gt_sum = grp["gt_summary"][()]
            vm = compute_mrhisum_metrics(
                out.squeeze().cpu().numpy(),
                gtscore.cpu().numpy(),
                change_points=cps,
                gt_summary=gt_sum,
                uniform_clip=5,
            )
            m50s.append(vm["map50"])
            m15s.append(vm["map15"])
            if "f1_score" in vm:
                f1s.append(vm["f1_score"])
            taus.append(vm["kendall_tau"])
            rhos.append(vm["spearman_rho"])
    finally:
        if gt_hdf is not None:
            gt_hdf.close()
    return {
        "mse": float(np.mean(losses)),
        "kendall_tau": float(np.mean(taus)),
        "spearman_rho": float(np.mean(rhos)),
        "map50": float(np.mean(m50s)),
        "map15": float(np.mean(m15s)),
        "f1_score": float(np.mean(f1s)) if f1s else 0.0,
        "n_videos": len(losses),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Train ProSEC on Mr. HiSum.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/MrHiSum"))
    parser.add_argument("--ckpt_path", type=Path, default=Path("checkpoints/ProSEC/MrHiSum/best.pt"))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--min_lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-7)
    parser.add_argument("--mse_weight", type=float, default=2.0)
    parser.add_argument("--head_dropout", type=float, default=0.1)

    parser.add_argument("--num_prototypes", type=int, default=4)
    parser.add_argument("--kmeans_iters", type=int, default=3)
    parser.add_argument("--subspace_dim", type=int, default=32)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--module_dropout", type=float, default=0.2)
    parser.add_argument("--raw_dropout", type=float, default=0.5)
    parser.add_argument("--exclude_radius", type=int, default=8)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.device != "cpu" and torch.cuda.is_available():
        torch.cuda.set_device(args.device)
    elif args.device != "cpu":
        args.device = "cpu"
    set_seed(args.seed, args.device)

    feat_h5, gt_h5, split_json = resolve_mrhisum_paths(args.data_dir)
    tr_loader = create_mrhisum_loader(feat_h5, split_json, "train", shuffle=True, gt_h5_path=gt_h5)
    va_loader = create_mrhisum_loader(feat_h5, split_json, "val", shuffle=False, gt_h5_path=gt_h5)

    model_kwargs = dict(
        input_dim=1024,
        backbone_dim=1024,
        num_prototypes=args.num_prototypes,
        kmeans_iters=args.kmeans_iters,
        subspace_dim=args.subspace_dim,
        num_heads=args.num_heads,
        module_dropout=args.module_dropout,
        raw_dropout=args.raw_dropout,
        exclude_radius=args.exclude_radius,
        backbone_dropout_on=False,
        backbone_dropout_ratio=0.0,
        head_dropout=args.head_dropout,
    )

    model = build_prosec(pretrained_backbone=True, **model_kwargs).to(args.device)

    bce_crit = torch.nn.BCEWithLogitsLoss()
    mse_crit = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.min_lr)

    bs = int(args.batch_size)
    n_tr = len(tr_loader)
    best_score = -1e9
    best_epoch = 0

    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        cur_lr = optimizer.param_groups[0]["lr"]
        model.train()
        optimizer.zero_grad()
        tls = []
        for idx, (feat, gt, _) in enumerate(
            tqdm(tr_loader, total=n_tr, ncols=80, leave=False, desc=f"Ep{ep:02d}/{args.epochs}"), start=1
        ):
            logits = model(feat.to(args.device), return_logits=True)
            gt_d = gt.to(args.device)
            loss = bce_crit(logits, gt_d) + float(args.mse_weight) * mse_crit(torch.sigmoid(logits), gt_d)
            grp_start = ((idx - 1) // bs) * bs
            denom = min(bs, n_tr - grp_start)
            (loss / float(denom)).backward()
            tls.append(float(loss.detach().item()))
            if idx % bs == 0 or idx == n_tr:
                optimizer.step()
                optimizer.zero_grad()
        scheduler.step()
        t_tr = time.perf_counter() - t0

        val_m = evaluate_mrhisum(model, va_loader, args.device, gt_h5_path=gt_h5)
        sel_score = val_m["f1_score"] + val_m["map50"] + val_m["map15"]
        mark = ""
        if sel_score > best_score:
            best_score = sel_score
            best_epoch = ep
            save_checkpoint_atomic(
                {
                    "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "config": model_kwargs,
                    "metadata": {"dataset": "MrHiSum", "best_epoch": best_epoch, "val_metrics": val_m},
                },
                args.ckpt_path,
            )
            mark = " *BEST*"
        print(
            f"[Epoch {ep:02d}/{args.epochs} lr={cur_lr:.2e}] loss={np.mean(tls):.5f} | "
            f"val tau={val_m['kendall_tau']:.4f} rho={val_m['spearman_rho']:.4f} | "
            f"mAP50={val_m['map50']:.2f}% mAP15={val_m['map15']:.2f}% | time={t_tr:.1f}s{mark}",
            flush=True,
        )

    print(f"[DONE] best_epoch={best_epoch} -> {args.ckpt_path}")


if __name__ == "__main__":
    main()
