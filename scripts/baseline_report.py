"""Evaluate the two reviewer-requested robust-training baselines on NOT-156.

Baselines (seed 1, same warm start / recipe / epochs as FT):
  na_s1* : fine-tuning + random visible Gaussian-noise augmentation
  md_s1* : fine-tuning + random modality dropout

Usage: python baseline_report.py
Writes baseline_report.txt and baseline_metrics.json.
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from eval_not156 import evaluate_one

ROOT = Path(__file__).resolve().parent
WS = ROOT / "SEATrack" / "RGBT_workspace"
GT = ROOT / "NOT156_test_lasher"
KEYS = ["SR_AUC", "PR@20", "PR@0.05", "PR@0.1", "SR@0.5", "mean_iou"]

VARIANTS = [
    "ft_s1", "ft_s1_noise_vis_2.0", "ft_s1_drop_vis", "ft_s1_poisson_vis_8", "ft_s1_lowlight_vis",
    "na_s1", "na_s1_noise_vis_2.0", "na_s1_drop_vis", "na_s1_poisson_vis_8", "na_s1_lowlight_vis",
    "md_s1", "md_s1_noise_vis_2.0", "md_s1_drop_vis", "md_s1_poisson_vis_8", "md_s1_lowlight_vis",
    "b_s1", "b_s1_noise_vis_2.0", "b_s1_drop_vis",
    "b_s0", "b_s0_noise_vis_2.0", "b_s0_drop_vis",
    "b_s0_poisson_vis_8", "b_s0_lowlight_vis",
]

CONDITIONS = {
    "clean": ("ft_s1", "na_s1", "md_s1"),
    "noise2": ("ft_s1_noise_vis_2.0", "na_s1_noise_vis_2.0", "md_s1_noise_vis_2.0"),
    "drop_vis": ("ft_s1_drop_vis", "na_s1_drop_vis", "md_s1_drop_vis"),
    "poisson8": ("ft_s1_poisson_vis_8", "na_s1_poisson_vis_8", "md_s1_poisson_vis_8"),
    "lowlight": ("ft_s1_lowlight_vis", "na_s1_lowlight_vis", "md_s1_lowlight_vis"),
}

PAIRS = [
    ("na_s1", "ft_s1"), ("md_s1", "ft_s1"), ("na_s1", "md_s1"),
    ("na_s1_noise_vis_2.0", "ft_s1_noise_vis_2.0"), ("md_s1_noise_vis_2.0", "ft_s1_noise_vis_2.0"),
    ("na_s1_drop_vis", "ft_s1_drop_vis"), ("md_s1_drop_vis", "ft_s1_drop_vis"),
    ("na_s1_poisson_vis_8", "ft_s1_poisson_vis_8"), ("md_s1_poisson_vis_8", "ft_s1_poisson_vis_8"),
    ("na_s1_lowlight_vis", "ft_s1_lowlight_vis"), ("md_s1_lowlight_vis", "ft_s1_lowlight_vis"),
    ("na_s1_noise_vis_2.0", "b_s1_noise_vis_2.0"), ("na_s1_drop_vis", "b_s1_drop_vis"),
]


def collect():
    out = {}
    for v in VARIANTS:
        d = WS / v / "NOT156"
        if not d.is_dir():
            continue
        per = {}
        for f in sorted(d.glob("*.txt")):
            g = GT / f.stem / "visible.txt"
            if not g.exists():
                continue
            r = evaluate_one(g, f)
            if r is not None:
                per[f.stem] = {k: r[k] for k in KEYS}
        if len(per) == 50:
            out[v] = per
        elif per:
            print(f"[warn] {v}: only {len(per)}/50 sequences parsed")
    return out


def mean(data, v, k="SR_AUC"):
    return float(np.mean([data[v][s][k] for s in data[v]]))


def main():
    data = collect()
    seqs = sorted(set.intersection(*[set(v) for v in data.values()]))
    lines = [f"common sequences: {len(seqs)}; available variants: {list(data)}", ""]

    lines.append("=== SR_AUC / PR@20 by condition ===")
    header = f"{'condition':10s} {'variant':20s} {'SR_AUC':>8s} {'PR@20':>8s} {'SR@0.5':>8s}"
    lines.append(header)
    for cond, vs in CONDITIONS.items():
        for v in vs:
            if v in data:
                lines.append(f"{cond:10s} {v:20s} {mean(data,v,'SR_AUC'):8.4f} "
                             f"{mean(data,v,'PR@20'):8.4f} {mean(data,v,'SR@0.5'):8.4f}")
        lines.append("")

    lines.append("=== paired Wilcoxon (two-sided), n=%d ===" % len(seqs))
    tests = []
    for a, b in PAIRS:
        if a not in data or b not in data:
            continue
        for k in ["SR_AUC", "PR@20"]:
            xa = np.array([data[a][s][k] for s in seqs])
            xb = np.array([data[b][s][k] for s in seqs])
            d = xa - xb
            try:
                r = wilcoxon(xa, xb, alternative="two-sided")
                W, p = float(r.statistic), float(r.pvalue)
            except Exception:
                W, p = 0.0, 1.0
            row = dict(a=a, b=b, metric=k, mean_a=float(xa.mean()), mean_b=float(xb.mean()),
                       diff=float(d.mean()), n_better=int((d > 0).sum()),
                       n_worse=int((d < 0).sum()), W=W, p=p)
            tests.append(row)
            lines.append(f"{a:28s} vs {b:26s} {k:6s} diff={d.mean():+.4f}  "
                         f"better/worse={(d>0).sum():2d}/{(d<0).sum():<2d} p={p:.4g}")

    (ROOT / "baseline_report.txt").write_text("\n".join(lines), encoding="utf-8")
    (ROOT / "baseline_metrics.json").write_text(
        json.dumps({"per_sequence": {v: {s: data[v][s] for s in seqs} for v in data},
                    "tests": tests}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()