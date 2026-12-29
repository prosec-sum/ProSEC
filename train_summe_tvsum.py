"""Train ProSEC on SumMe and TVSum (5-fold cross-validation)."""
import argparse
import copy
import json
import os
from pathlib import Path
import random
import tempfile
import time

import h5py
import numpy as np
import torch
from tqdm import tqdm

from data_utils import (
    compute_rank_correlation,
    create_summe_tvsum_loaders,
    generate_summary,
    load_tvsum_user_scores,
)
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


def parse_args():
    parser = argparse.ArgumentParser(description="Train ProSEC on SumMe and TVSum (5-fold CV).")
    parser.add_argument("--datasets", nargs="+", default=["SumMe", "TVSum"], choices=["SumMe", "TVSum"])
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument("--splits_dir", type=Path, default=Path("splits"))
    parser.add_argument("--ckpt_dir", type=Path, default=Path("checkpoints/ProSEC"))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-7)

    parser.add_argument("--num_prototypes", type=int, default=4)
    parser.add_argument("--kmeans_iters", type=int, default=3)
    parser.add_argument("--subspace_dim", type=int, default=32)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--module_dropout", type=float, default=0.2)
    parser.add_argument("--raw_dropout", type=float, default=0.5)
    parser.add_argument("--exclude_radius", type=int, default=8)
    parser.add_argument("--splits", nargs="*", type=int, default=None, help="Optional 1-indexed fold list (e.g. 1 2).")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.device != "cpu" and torch.cuda.is_available():
        torch.cuda.set_device(args.device)
    elif args.device != "cpu":
        args.device = "cpu"
    set_seed(args.seed, args.device)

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
        backbone_dropout_on=True,
        backbone_dropout_ratio=0.6,
        head_dropout=None,
    )

    for dataset in args.datasets:
        user_scores = load_tvsum_user_scores(args.data_dir) if dataset == "TVSum" else None
        h5_path = args.data_dir / f"eccv16_dataset_{dataset.lower()}_google_pool5.h5"
        loaders = create_summe_tvsum_loaders(dataset, args.data_dir, args.splits_dir)

        split_taus, split_rhos = [], []
        for split_idx, (train_loader, test_loader) in enumerate(loaders, start=1):
            if args.splits is not None and split_idx not in args.splits:
                continue

            model = build_prosec(pretrained_backbone=True, **model_kwargs).to(args.device)
            criterion = torch.nn.MSELoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

            best_tau, best_rho = -1.0, -1.0
            best_epoch = 0
            best_state = None
            t_start = time.perf_counter()

            for epoch in tqdm(range(1, args.epochs + 1), ncols=80, desc=f"{dataset} Split {split_idx}"):
                model.train()
                for feature, gtscore, _, _ in train_loader:
                    feature = feature.to(args.device)
                    gtscore = gtscore.to(args.device)
                    output = model(feature)
                    loss = criterion(output, gtscore)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                model.eval()
                val_taus, val_rhos = [], []
                with torch.no_grad(), h5py.File(h5_path, "r") as hdf:
                    for feature, _, ds_name, vid in test_loader:
                        output = model(feature.to(args.device))
                        scores = output.squeeze().cpu().numpy().tolist()
                        user_summary = np.array(hdf[vid]["user_summary"])
                        cps = np.array(hdf[f"{vid}/change_points"])
                        n_frames = np.array(hdf[f"{vid}/n_frames"])
                        picks = np.array(hdf[f"{vid}/picks"])
                        summary = generate_summary([cps], [scores], [n_frames], [picks])[0]
                        if ds_name == "SumMe":
                            rho, tau = compute_rank_correlation([summary], [vid], ds_name, user_summary)
                        else:
                            rho, tau = compute_rank_correlation([scores], [vid], ds_name, user_scores)
                        val_taus.append(tau)
                        val_rhos.append(rho)

                mean_tau = float(np.mean(val_taus))
                mean_rho = float(np.mean(val_rhos))
                if mean_tau > best_tau and mean_rho > best_rho:
                    best_tau, best_rho = mean_tau, mean_rho
                    best_epoch = epoch
                    best_state = copy.deepcopy(model.state_dict())

            ckpt_path = args.ckpt_dir / dataset / f"split{split_idx}.pt"
            save_checkpoint_atomic(
                {
                    "model_state_dict": best_state,
                    "config": model_kwargs,
                    "metadata": {
                        "dataset": dataset,
                        "split": split_idx,
                        "best_epoch": best_epoch,
                        "kendall_tau": best_tau,
                        "spearman_rho": best_rho,
                    },
                },
                ckpt_path,
            )
            split_taus.append(best_tau)
            split_rhos.append(best_rho)
            print(
                f"[{dataset} Split {split_idx}] best_epoch={best_epoch:3d} | "
                f"tau={best_tau:.4f} | rho={best_rho:.4f} | "
                f"elapsed={time.perf_counter() - t_start:.1f}s -> {ckpt_path}"
            )

        if split_taus:
            print(
                f"[FINAL {dataset}] Kendall's tau={np.mean(split_taus):.4f}, "
                f"Spearman's rho={np.mean(split_rhos):.4f}\n"
            )


if __name__ == "__main__":
    main()
