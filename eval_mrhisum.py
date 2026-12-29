"""Evaluate a ProSEC checkpoint on Mr. HiSum."""
import argparse
import json
from pathlib import Path

import torch

from data_utils import create_mrhisum_loader
from data_utils.mrhisum import resolve_mrhisum_paths
from prosec import build_prosec
from train_mrhisum import evaluate_mrhisum


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate ProSEC on Mr. HiSum.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/MrHiSum"))
    parser.add_argument("--ckpt_path", type=Path, default=Path("checkpoints/ProSEC/MrHiSum/best.pt"))
    parser.add_argument("--splits", nargs="+", default=["test"], choices=["val", "test"])
    parser.add_argument("--out_json", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.device != "cpu" and not torch.cuda.is_available():
        args.device = "cpu"
    if not args.ckpt_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {args.ckpt_path}")

    feat_h5, gt_h5, split_json = resolve_mrhisum_paths(args.data_dir)
    payload = torch.load(str(args.ckpt_path), map_location=args.device)
    state = payload["model_state_dict"] if isinstance(payload, dict) and "model_state_dict" in payload else payload
    cfg = (
        payload.get("config", {"backbone_dropout_on": False, "backbone_dropout_ratio": 0.0, "head_dropout": 0.1})
        if isinstance(payload, dict)
        else {"backbone_dropout_on": False, "backbone_dropout_ratio": 0.0, "head_dropout": 0.1}
    )

    model = build_prosec(pretrained_backbone=False, **cfg).to(args.device)
    model.load_state_dict(state, strict=True)
    model.eval()

    results = {}
    for sp in args.splits:
        loader = create_mrhisum_loader(feat_h5, split_json, sp, shuffle=False, gt_h5_path=gt_h5)
        m = evaluate_mrhisum(model, loader, args.device, gt_h5_path=gt_h5)
        results[sp] = m
        print(
            f"[Mr. HiSum {sp}] tau={m['kendall_tau']:.4f} | rho={m['spearman_rho']:.4f} | "
            f"mAP50={m['map50']:.2f}% | mAP15={m['map15']:.2f}% | F1={m['f1_score']:.2f}%"
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
