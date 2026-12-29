"""Train ProSEC on VideoXum."""
import argparse
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch
from tqdm import tqdm

from data_utils import compute_videoxum_metrics, create_videoxum_loader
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
def evaluate_videoxum(model, loader, device: str, summary_ratio: float = 0.15):
    model.eval()
    mse_crit = torch.nn.MSELoss()
    f1_avgs, f1_maxs, taus, rhos, losses = [], [], [], [], []
    diag_sums, diag_n = {}, 0
    for feature, gtscore, vsum_onehot, _ in loader:
        feature = feature.to(device)
        gtscore = gtscore.to(device)
        output, diag = model(feature, return_diagnostics=True)
        losses.append(float(mse_crit(output, gtscore).item()))
        for key in ("bpcm_gate", "contrast_gate", "appearance_gate_mean", "dynamics_gate_mean"):
            if key in diag:
                diag_sums[key] = diag_sums.get(key, 0.0) + float(diag[key].item())
        diag_n += 1
        vm = compute_videoxum_metrics(output.squeeze().cpu().numpy(), vsum_onehot, summary_ratio=summary_ratio)
        f1_avgs.append(vm["f1_avg"])
        f1_maxs.append(vm["f1_max"])
        taus.append(vm["kendall_tau"])
        rhos.append(vm["spearman_rho"])
    return {
        "mse": float(np.mean(losses)),
        "f1_avg": float(np.mean(f1_avgs)),
        "f1_max": float(np.mean(f1_maxs)),
        "kendall_tau": float(np.mean(taus)),
        "spearman_rho": float(np.mean(rhos)),
        "n_videos": len(losses),
        "diagnostics": {k: v / max(1, diag_n) for k, v in diag_sums.items()},
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Train ProSEC on VideoXum.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/VideoXum"))
    parser.add_argument("--ckpt_path", type=Path, default=Path("checkpoints/ProSEC/VideoXum/best.pt"))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-7)
    parser.add_argument("--summary_ratio", type=float, default=0.15)
    parser.add_argument("--preload_workers", type=int, default=8)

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

    model_kwargs = dict(
        input_dim=768,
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

    train_loader = create_videoxum_loader(
        args.data_dir, split="train", shuffle=True, preload_workers=args.preload_workers
    )
    val_loader = create_videoxum_loader(
        args.data_dir, split="val", shuffle=False, preload_workers=args.preload_workers
    )

    model = build_prosec(pretrained_backbone=True, **model_kwargs).to(args.device)

    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_rank_sum = -1e9
    best_epoch = 0
    n_train = len(train_loader)
    accum = int(args.batch_size)

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad()
        train_losses = []
        pending = 0

        for step_idx, (feature, gtscore, _, _) in enumerate(
            tqdm(train_loader, total=n_train, ncols=80, leave=False, desc=f"Ep{epoch:02d}/{args.epochs}"), start=1
        ):
            logits = model(feature.to(args.device), return_logits=True)
            loss = criterion(logits, gtscore.to(args.device))
            remaining = n_train - (step_idx - 1) + pending
            denom = min(accum, remaining) if (n_train - step_idx) < (accum - pending - 1) else accum
            (loss / float(denom)).backward()
            train_losses.append(float(loss.detach().item()))
            pending += 1
            if pending == accum or step_idx == n_train:
                optimizer.step()
                optimizer.zero_grad()
                pending = 0

        t_train = time.perf_counter() - t0
        val_m = evaluate_videoxum(model, val_loader, args.device, summary_ratio=args.summary_ratio)
        rank_sum = val_m["kendall_tau"] + val_m["spearman_rho"]
        mark = ""
        if rank_sum > best_rank_sum:
            best_rank_sum = rank_sum
            best_epoch = epoch
            save_checkpoint_atomic(
                {
                    "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "config": model_kwargs,
                    "metadata": {"dataset": "VideoXum", "best_epoch": best_epoch, "val_metrics": val_m},
                },
                args.ckpt_path,
            )
            mark = " *BEST*"
        print(
            f"[Epoch {epoch:02d}/{args.epochs}] bce={np.mean(train_losses):.5f} | "
            f"val F1@15%={val_m['f1_avg']:.2f}% | tau={val_m['kendall_tau']:.4f} | "
            f"rho={val_m['spearman_rho']:.4f} | time={t_train:.1f}s{mark}",
            flush=True,
        )

    print(f"[DONE] best_epoch={best_epoch} -> {args.ckpt_path}")


if __name__ == "__main__":
    main()
