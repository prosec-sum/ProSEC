"""Evaluate a ProSEC checkpoint on VideoXum."""
import argparse
import json
from pathlib import Path

import torch

from data_utils import create_videoxum_loader
from prosec import build_prosec
from train_videoxum import evaluate_videoxum


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate ProSEC on VideoXum.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/VideoXum"))
    parser.add_argument("--ckpt_path", type=Path, default=Path("checkpoints/ProSEC/VideoXum/best.pt"))
    parser.add_argument("--splits", nargs="+", default=["test"], choices=["val", "test"])
    parser.add_argument("--summary_ratio", type=float, default=0.15)
    parser.add_argument("--preload_workers", type=int, default=8)
    parser.add_argument("--out_json", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.device != "cpu" and not torch.cuda.is_available():
        args.device = "cpu"
    if not args.ckpt_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {args.ckpt_path}")

    payload = torch.load(str(args.ckpt_path), map_location=args.device)
    state = payload["model_state_dict"] if isinstance(payload, dict) and "model_state_dict" in payload else payload
    cfg = payload.get("config", {"input_dim": 768}) if isinstance(payload, dict) else {"input_dim": 768}

    model = build_prosec(pretrained_backbone=False, **cfg).to(args.device)
    model.load_state_dict(state, strict=True)
    model.eval()

    results = {}
    for sp in args.splits:
        loader = create_videoxum_loader(
            args.data_dir, split=sp, shuffle=False, preload_workers=args.preload_workers
        )
        m = evaluate_videoxum(model, loader, args.device, summary_ratio=args.summary_ratio)
        results[sp] = m
        d = m.get("diagnostics", {})
        print(
            f"[VideoXum {sp}] F1@15%={m['f1_avg']:.2f}% (F1-max={m['f1_max']:.2f}%) | "
            f"tau={m['kendall_tau']:.4f} | rho={m['spearman_rho']:.4f} | "
            f"gates=(bpcm={d.get('bpcm_gate', 0):.3f}, con={d.get('contrast_gate', 0):.3f}, "
            f"app/dyn={d.get('appearance_gate_mean', 0):.2f}/{d.get('dynamics_gate_mean', 0):.2f})"
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
