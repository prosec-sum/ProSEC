"""Evaluate ProSEC checkpoints on SumMe and TVSum (5-fold cross-validation)."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from data_utils import (
    compute_rank_correlation,
    create_summe_tvsum_loaders,
    generate_summary,
    load_tvsum_user_scores,
)
from prosec import build_prosec


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate ProSEC on SumMe and TVSum.")
    parser.add_argument("--datasets", nargs="+", default=["SumMe", "TVSum"], choices=["SumMe", "TVSum"])
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument("--splits_dir", type=Path, default=Path("splits"))
    parser.add_argument("--ckpt_dir", type=Path, default=Path("checkpoints/ProSEC"))
    parser.add_argument("--out_json", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    return parser.parse_args()


def load_ckpt_state_and_cfg(ckpt_path: Path, device: str):
    payload = torch.load(str(ckpt_path), map_location=device)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        return payload["model_state_dict"], payload.get("config", {})
    if isinstance(payload, dict) and "state_dict" in payload:
        return payload["state_dict"], payload.get("config", {})
    return payload, {}


def main():
    args = parse_args()
    if args.device != "cpu" and not torch.cuda.is_available():
        args.device = "cpu"

    summary_out = {}
    for dataset in args.datasets:
        user_scores = load_tvsum_user_scores(args.data_dir) if dataset == "TVSum" else None
        h5_path = args.data_dir / f"eccv16_dataset_{dataset.lower()}_google_pool5.h5"
        loaders = create_summe_tvsum_loaders(dataset, args.data_dir, args.splits_dir)

        split_taus, split_rhos = [], []
        split_details = []
        for split_idx, (_, test_loader) in enumerate(loaders, start=1):
            ckpt_path = args.ckpt_dir / dataset / f"split{split_idx}.pt"
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
            state, cfg = load_ckpt_state_and_cfg(ckpt_path, args.device)
            model = build_prosec(pretrained_backbone=False, **cfg).to(args.device)
            model.load_state_dict(state, strict=True)
            model.eval()

            taus, rhos = [], []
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
                    taus.append(tau)
                    rhos.append(rho)

            st, sr = float(np.mean(taus)), float(np.mean(rhos))
            split_taus.append(st)
            split_rhos.append(sr)
            split_details.append({"split": split_idx, "kendall_tau": st, "spearman_rho": sr})
            print(f"[{dataset} Split {split_idx}] Kendall's tau={st:.4f}, Spearman's rho={sr:.4f}")

        ft, fr = float(np.mean(split_taus)), float(np.mean(split_rhos))
        print(f"[FINAL {dataset}] Kendall's tau={ft:.4f}, Spearman's rho={fr:.4f}\n")
        summary_out[dataset] = {
            "splits": split_details,
            "final": {"kendall_tau": ft, "spearman_rho": fr},
        }

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary_out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
