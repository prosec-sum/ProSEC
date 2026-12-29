"""Duration-imbalance stress test (1x-8x) and real-video stratification analysis."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from data_utils import (
    compute_rank_correlation,
    generate_summary,
    load_splits,
    load_tvsum_user_scores,
)
from prosec import build_prosec


def select_redundant_segment(cps, picks, gt_vec):
    """Select one contiguous non-key shot interval (~15% of T, disjoint from top-15% GT key frames)."""
    t_len = len(gt_vec)
    k_key = max(1, int(round(0.15 * t_len)))
    order = np.argsort(-gt_vec, kind="mergesort")
    key_set = set(order[:k_key].tolist())

    shots = []
    for s_raw, e_raw in cps:
        idx = np.where((picks >= s_raw) & (picks <= e_raw))[0]
        if len(idx) > 0:
            s_i, e_i = int(idx[0]), int(idx[-1]) + 1
            ov = sum(1 for t in range(s_i, e_i) if t in key_set)
            shots.append((s_i, e_i, float(gt_vec[s_i:e_i].mean()), ov))

    zero_ov = [i for i, sh in enumerate(shots) if sh[3] == 0]
    seed_i = (
        min(zero_ov, key=lambda i: (shots[i][2], -(shots[i][1] - shots[i][0])))
        if zero_ov
        else min(range(len(shots)), key=lambda i: (shots[i][3], shots[i][2]))
    )

    lo_i, hi_i = seed_i, seed_i
    cur_s, cur_e = shots[seed_i][0], shots[seed_i][1]
    target_min = max(4, int(round(0.15 * t_len)))
    target_max = max(target_min, int(np.floor(0.25 * t_len)))

    while (cur_e - cur_s) < target_min:
        cands = []
        if lo_i - 1 >= 0 and (cur_e - shots[lo_i - 1][0]) <= target_max and shots[lo_i - 1][3] == 0:
            ns = shots[lo_i - 1]
            cands.append(("L", ns[2], lo_i - 1, ns[0], cur_e))
        if hi_i + 1 < len(shots) and (shots[hi_i + 1][1] - cur_s) <= target_max and shots[hi_i + 1][3] == 0:
            ns = shots[hi_i + 1]
            cands.append(("R", ns[2], hi_i + 1, cur_s, ns[1]))
        if not cands:
            break
        cands.sort(key=lambda c: c[1])
        side, _, new_i, ns_i, ne_i = cands[0]
        if side == "L":
            lo_i = new_i
        else:
            hi_i = new_i
        cur_s, cur_e = ns_i, ne_i

    if (cur_e - cur_s) > target_max:
        best_s, best_m = cur_s, 1e9
        for st in range(cur_s, cur_e - target_max + 1):
            m = float(gt_vec[st : st + target_max].mean())
            if m < best_m:
                best_m, best_s = m, st
        cur_s, cur_e = best_s, best_s + target_max

    return cur_s, cur_e, key_set


@torch.no_grad()
def raw_spherical_kmeans_max_occ(x_np, k: int = 4, iters: int = 3, eps: float = 1e-6) -> float:
    """Compute model-agnostic maximum cluster occupancy via spherical k-means on raw features."""
    x = torch.from_numpy(x_np).float()
    centered = x - x.mean(0, keepdim=True)
    u = centered / (centered.square().sum(-1, keepdim=True) + eps * eps).sqrt()
    t_len = u.shape[0]
    g = min(k, t_len)
    sim = u @ u.T
    first = centered.square().sum(-1).argmin()
    selected = torch.zeros(t_len, dtype=torch.bool)
    selected[first] = True
    anchors = [first]
    max_sim = sim[first].clone()
    for _ in range(1, g):
        idx = max_sim.masked_fill(selected, 2.0).argmin()
        anchors.append(idx)
        selected[idx] = True
        max_sim = torch.maximum(max_sim, sim[idx])
    centroids = u[torch.stack(anchors)]
    for _ in range(iters):
        labels = (u @ centroids.T).argmax(dim=-1)
        assign = F.one_hot(labels, num_classes=g).float()
        sums = assign.T @ u
        nonempty = assign.sum(0, keepdim=True).T > 0
        upd = sums / (sums.square().sum(-1, keepdim=True) + eps * eps).sqrt()
        centroids = torch.where(nonempty, upd, centroids)
    labels = (u @ centroids.T).argmax(dim=-1)
    counts = torch.bincount(labels, minlength=g).float()
    return float((counts / float(t_len)).max().item())


def top15_overlap(scores, key_set) -> float:
    k = len(key_set)
    top_pred = set(np.argsort(-scores, kind="mergesort")[:k].tolist())
    return float(len(top_pred & key_set)) / float(k)


def parse_args():
    parser = argparse.ArgumentParser(description="Duration-imbalance stress test & stratification for ProSEC.")
    parser.add_argument("--datasets", nargs="+", default=["SumMe", "TVSum"], choices=["SumMe", "TVSum"])
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument("--splits_dir", type=Path, default=Path("splits"))
    parser.add_argument("--ckpt_dir", type=Path, default=Path("checkpoints/ProSEC"))
    parser.add_argument("--mode", choices=["tail", "inplace"], default="tail")
    parser.add_argument("--out_json", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.device != "cpu" and not torch.cuda.is_available():
        args.device = "cpu"
    device = torch.device(args.device)
    multipliers = [1, 2, 4, 8]
    output_summary = {}

    for ds in args.datasets:
        h5_path = args.data_dir / f"eccv16_dataset_{ds.lower()}_google_pool5.h5"
        user_scores = load_tvsum_user_scores(args.data_dir) if ds == "TVSum" else None
        splits = load_splits(ds, args.splits_dir)

        vids_meta = {}
        with h5py.File(h5_path, "r") as hf:
            for vid in sorted(hf.keys(), key=lambda s: int(s.split("_")[1])):
                g = hf[vid]
                feat = np.array(g["features"], dtype=np.float32)
                cps = np.array(g["change_points"])
                n_frames = np.array(g["n_frames"])
                picks = np.array(g["picks"])
                user_summary = np.array(g["user_summary"])
                gt_vec = np.array(g["gtscore"], dtype=np.float32) if ds == "TVSum" else user_summary.mean(axis=0)[picks].astype(np.float32)
                s_i, e_i, key_set = select_redundant_segment(cps, picks, gt_vec)
                vids_meta[vid] = dict(
                    feat=feat, cps=cps, n_frames=n_frames, picks=picks,
                    user_summary=user_summary, s_i=s_i, e_i=e_i, key_set=key_set,
                    max_occ=raw_spherical_kmeans_max_occ(feat, k=4, iters=3),
                )

        per_m = {m: {"tau": [], "rho": [], "ov15": []} for m in multipliers}
        per_vid_m1 = {}

        for sp_idx, (_, test_vids) in enumerate(splits, start=1):
            ckpt_path = args.ckpt_dir / ds / f"split{sp_idx}.pt"
            payload = torch.load(str(ckpt_path), map_location=device)
            state = payload["model_state_dict"] if isinstance(payload, dict) and "model_state_dict" in payload else payload
            cfg = payload.get("config", {}) if isinstance(payload, dict) else {}
            model = build_prosec(pretrained_backbone=False, **cfg).to(device)
            model.load_state_dict(state, strict=True)
            model.eval()

            sp_acc = {m: {"tau": [], "rho": [], "ov15": []} for m in multipliers}
            with torch.no_grad():
                for vid in test_vids:
                    vm = vids_meta[vid]
                    feat = vm["feat"]
                    t_len = feat.shape[0]
                    s_i, e_i = vm["s_i"], vm["e_i"]
                    seg = feat[s_i:e_i]
                    seg_len = e_i - s_i

                    for m in multipliers:
                        if m == 1:
                            seq_m = feat
                        elif args.mode == "tail":
                            seq_m = np.concatenate([feat] + [seg] * (m - 1), axis=0)
                        else:
                            seq_m = np.concatenate([feat[:e_i]] + [seg] * (m - 1) + [feat[e_i:]], axis=0)

                        inp = torch.from_numpy(seq_m).to(device).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)
                        sc_all = model(inp).squeeze().cpu().numpy()
                        if m == 1 or args.mode == "tail":
                            orig_sc = sc_all[:t_len]
                        else:
                            orig_sc = np.concatenate([sc_all[:e_i], sc_all[e_i + (m - 1) * seg_len :]], axis=0)

                        if ds == "SumMe":
                            summ = generate_summary([vm["cps"]], [orig_sc.tolist()], [vm["n_frames"]], [vm["picks"]])[0]
                            rho_g, tau_g = compute_rank_correlation([summ], [vid], ds, vm["user_summary"])
                        else:
                            rho_g, tau_g = compute_rank_correlation([orig_sc.tolist()], [vid], ds, user_scores)
                        sp_acc[m]["tau"].append(tau_g)
                        sp_acc[m]["rho"].append(rho_g)
                        sp_acc[m]["ov15"].append(top15_overlap(orig_sc, vm["key_set"]))
                        if m == 1:
                            per_vid_m1[vid] = (tau_g, rho_g, vm["max_occ"])

            for m in multipliers:
                for k in ("tau", "rho", "ov15"):
                    per_m[m][k].append(float(np.mean(sp_acc[m][k])))

        med_occ = float(np.median([v[2] for v in per_vid_m1.values()]))
        low = [v for v in per_vid_m1.values() if v[2] <= med_occ]
        high = [v for v in per_vid_m1.values() if v[2] > med_occ]

        stress_summary = {
            f"{m}x": {k: float(np.mean(per_m[m][k])) for k in ("tau", "rho", "ov15")} for m in multipliers
        }
        strat_summary = {
            "median_max_occ": med_occ,
            "low_n": len(low),
            "low_tau": float(np.mean([v[0] for v in low])),
            "low_rho": float(np.mean([v[1] for v in low])),
            "high_n": len(high),
            "high_tau": float(np.mean([v[0] for v in high])),
            "high_rho": float(np.mean([v[1] for v in high])),
        }
        output_summary[ds] = {"mode": args.mode, "stress_test": stress_summary, "stratification": strat_summary}

        print(f"=== {ds} (mode={args.mode}) ===")
        for m in multipliers:
            s = stress_summary[f"{m}x"]
            print(f"  {m}x: tau={s['tau']:.4f}, rho={s['rho']:.4f}, top15_ov={s['ov15']:.4f}")
        print(
            f"  Stratification (median max_occ={med_occ:.3f}): "
            f"Low(n={len(low)}) tau={strat_summary['low_tau']:.4f} | "
            f"High(n={len(high)}) tau={strat_summary['high_tau']:.4f}\n"
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(output_summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
