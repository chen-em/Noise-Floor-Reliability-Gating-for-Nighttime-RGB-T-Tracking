"""Per-sequence evaluation and paired Wilcoxon tests for NOT-156 variants.

Computes per-sequence metrics from the tracker output files and runs
two-sided Wilcoxon signed-rank tests between selected pairs of variants.
Writes a JSON summary next to the outputs and prints a readable table.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from eval_not156 import evaluate_one

ROOT = Path(os.environ.get("NOTFUSION_ROOT", r"D:/DataMining/2026NOTFusion"))
GT_DIR = Path(os.environ.get("NOT156_DIR", str(ROOT / "NOT156_test_lasher")))
RES_ROOT = Path(os.environ.get("NOT156_WS", str(ROOT / "SEATrack" / "RGBT_workspace")))
KEYS = ["SR_AUC", "PR@20", "PR@0.05", "SR@0.5", "mean_iou"]

PAIRS = [
    ("full", "qmr"),
    ("full", "ab_no_reliability"),
    ("full", "ab_no_attr"),
    ("full", "ab_no_noise"),
    ("full", "ft"),
    ("qmr", "ft"),
    ("full", "seatrack"),
    ("qmr", "seatrack"),
    ("ft", "seatrack"),
    # inference-time modality ablation contrasts (same corruption, different model)
    ("full", "ab_noreg"),
    ("full_drop_vis", "ft_drop_vis"),
    ("full_drop_vis", "seatrack_drop_vis"),
    ("ft_drop_vis", "seatrack_drop_vis"),
    ("full_noise_vis_2.0", "ft_noise_vis_2.0"),
    ("full_noise_vis_2.0", "seatrack_noise_vis_2.0"),
    ("ft_noise_vis_2.0", "seatrack_noise_vis_2.0"),
    ("full_drop_tir", "seatrack_drop_tir"),
    # ---- plan-B (closed-form NFRG, no L_nd) ----
    ("b_s0", "ft"), ("b_s0", "ft_s1"), ("b_s0", "ft_s2"),
    ("b_s0", "seatrack"), ("b_s0", "full"), ("b_s0", "ab_noreg"),
    ("b_s1", "ft_s1"), ("b_s2", "ft_s2"),
    ("b_s1", "b_s0"), ("b_s2", "b_s0"),
    ("b_s0", "b_nonda"),
    ("b_s0_noise_vis_2.0", "ft_noise_vis_2.0"),
    ("b_s0_noise_vis_2.0", "b_s0_drop_vis"),
    ("b_s0_noise_vis_2.0", "b_s0"),
    ("b_s0_drop_vis", "b_s0"),
    ("b_s0_drop_tir", "b_s0"),
    ("b_s0_noise_vis_1.0", "b_s0"),
    ("b_s0_noise_vis_1.0", "seatrack_noise_vis_1.0"),
    ("b_s0_noise_vis_2.0", "seatrack_noise_vis_2.0"),
    ("b_s0_drop_vis", "seatrack_drop_vis"),
    ("b_s0_nogate", "b_s0"),
    ("b_s0_nogate_drop_vis", "b_s0_drop_vis"),
    ("b_s0_nogate_noise_vis_2.0", "b_s0_noise_vis_2.0"),
    ("b_s0_nogate", "ft"),
    ("b_s0_nogate_drop_vis", "ft_drop_vis"),
    ("b_s0_nogate_noise_vis_2.0", "ft_noise_vis_2.0"),
]


def collect(variants):
    out = {}
    for v in variants:
        d = RES_ROOT / v / "NOT156"
        if not d.is_dir():
            print(f"[skip] {v}: no result dir")
            continue
        per = {}
        for res_file in sorted(d.glob("*.txt")):
            gt_file = GT_DIR / res_file.stem / "visible.txt"
            if not gt_file.exists():
                continue
            r = evaluate_one(gt_file, res_file)
            if r is not None:
                per[res_file.stem] = {k: r[k] for k in KEYS}
        if per:
            out[v] = per
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--out", default=str(ROOT / "per_sequence_metrics.json"))
    args = ap.parse_args()

    data = collect(args.variants)
    seqs = sorted(set.intersection(*[set(v.keys()) for v in data.values()])) if data else []
    print(f"variants: {list(data)}  common sequences: {len(seqs)}")

    print("\n=== per-sequence mean (same %d sequences) ===" % len(seqs))
    header = f"{'variant':<20}" + "".join(f"{k:>11}" for k in KEYS)
    print(header)
    for v, per in data.items():
        print(f"{v:<20}" + "".join(f"{np.mean([per[s][k] for s in seqs]):>11.4f}" for k in KEYS))

    print("\n=== paired Wilcoxon signed-rank (two-sided), n=%d ===" % len(seqs))
    rows = []
    for a, b in PAIRS:
        if a not in data or b not in data:
            continue
        for k in ["SR_AUC", "PR@20"]:
            xa = np.array([data[a][s][k] for s in seqs])
            xb = np.array([data[b][s][k] for s in seqs])
            d = xa - xb
            if np.allclose(d, 0):
                stat, p = 0.0, 1.0
            else:
                try:
                    r = wilcoxon(xa, xb, zero_method="wilcox", alternative="two-sided")
                    stat, p = float(r.statistic), float(r.pvalue)
                except Exception as e:  # noqa
                    stat, p = float("nan"), float("nan")
            row = {
                "a": a, "b": b, "metric": k,
                "mean_a": float(xa.mean()), "mean_b": float(xb.mean()),
                "mean_diff": float(d.mean()),
                "n_a_better": int((d > 0).sum()), "n_b_better": int((d < 0).sum()),
                "wilcoxon_stat": stat, "p_value": p,
            }
            rows.append(row)
            print(f"{a:>16} vs {b:<16} {k:<7} diff={row['mean_diff']:+.4f} "
                  f"better/worse={row['n_a_better']:>2}/{row['n_b_better']:<2} "
                  f"W={stat:8.1f} p={p:.4g}")

    Path(args.out).write_text(json.dumps({"per_sequence": data, "tests": rows}, indent=1))
    print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()