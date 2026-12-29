"""Aggregate NOT-156 metrics for all Plan-B variants and print paired tests.

Usage:  python summarize_planb.py [--json out.json]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_not156 import evaluate_one  # noqa: E402

ROOT = Path(__file__).resolve().parent
WS = Path(os.environ.get("NOT156_WS", str(ROOT / "SEATrack" / "RGBT_workspace")))
if not WS.exists():
    WS = Path(os.environ.get("NOT156_WS", "./RGBT_workspace"))
GT = Path(os.environ.get("NOT156_DIR", str(ROOT / "NOT156_test_lasher")))
if not GT.exists():
    GT = Path(os.environ.get("NOT156_DIR", "./data/NOT156_test"))
KEYS = ["SR_AUC", "PR@20", "PR@0.05", "PR@0.1", "SR@0.5", "mean_iou"]

VARIANTS = [
    "seatrack", "qmr", "ft", "ft_s1", "ft_s2",
    "b_s0", "b_s1", "b_s2", "b_nonda", "b_noaghm", "b_pretest",
    "b_s0_noise_vis_2.0", "b_s0_noise_vis_1.0", "b_s0_drop_vis", "b_s0_drop_tir",
    "b_s0_nogate", "b_s0_nogate_noise_vis_2.0", "b_s0_nogate_drop_vis",
    "b_s1_noise_vis_2.0", "b_s2_noise_vis_2.0", "b_s1_drop_vis",
    "b_nonda_noise_vis_2.0", "b_noaghm_noise_vis_2.0",
    "ft_noise_vis_2.0", "ft_drop_vis", "full", "full_drop_vis", "full_noise_vis_2.0",
    # Round-2 strengthening experiments (seeds x modality stress, w/o NFRG seeds,
    # realistic low-light degradations, FT+NFRG minimal recipe)
    "ft_s1_noise_vis_2.0", "ft_s2_noise_vis_2.0", "ft_s1_drop_vis", "ft_s2_drop_vis",
    "b_s2_drop_vis",
    "b_s1_nogate", "b_s1_nogate_noise_vis_2.0", "b_s1_nogate_drop_vis",
    "b_s2_nogate", "b_s2_nogate_noise_vis_2.0", "b_s2_nogate_drop_vis",
    "seatrack_gamma_vis_4.0", "seatrack_poisson_vis_8", "seatrack_lowlight_vis",
    "ft_s1_gamma_vis_4.0", "ft_s1_poisson_vis_8", "ft_s1_lowlight_vis",
    "b_s0_gamma_vis_4.0", "b_s0_poisson_vis_8", "b_s0_lowlight_vis",
    "b_s0_nogate_gamma_vis_4.0", "b_s0_nogate_poisson_vis_8", "b_s0_nogate_lowlight_vis",
    "ft_nfrg", "ft_nfrg_noise_vis_2.0", "ft_nfrg_drop_vis", "ft_nfrg_lowlight_vis",
]

PAIRS = [
    # main / seeds
    ("b_s0", "ft"), ("b_s1", "ft_s1"), ("b_s2", "ft_s2"),
    ("b_s0", "seatrack"), ("ft", "seatrack"), ("b_s0", "qmr"),
    ("b_s1", "b_s0"), ("b_s2", "b_s0"),
    ("ft_s1", "ft"), ("ft_s2", "ft"),
    ("b_s1", "ft"), ("b_s2", "ft"), ("b_s0", "ft_s1"), ("b_s0", "ft_s2"),
    # ablations (new recipe)
    ("b_s0", "b_nonda"), ("b_s0", "b_noaghm"),
    ("b_s0_nogate", "b_s0"),
    # modality stress tests
    ("b_s0_noise_vis_2.0", "ft_noise_vis_2.0"),
    ("b_s0_noise_vis_2.0", "b_s0_drop_vis"),
    ("b_s0_noise_vis_1.0", "b_s0_drop_vis"),
    ("ft_noise_vis_2.0", "ft_drop_vis"),
    ("b_s0_noise_vis_2.0", "b_s0"),
    ("b_s0_noise_vis_1.0", "b_s0"),
    ("b_s0_drop_vis", "b_s0"),
    ("b_s0_drop_tir", "b_s0"),
    ("b_s0_nogate_noise_vis_2.0", "b_s0_nogate_drop_vis"),
    ("b_s0_nogate_noise_vis_2.0", "b_s0_noise_vis_2.0"),
    ("b_s0_nogate_drop_vis", "b_s0_drop_vis"),
    ("b_s0_nogate_noise_vis_2.0", "ft_noise_vis_2.0"),
    ("b_s0_nogate_drop_vis", "ft_drop_vis"),
    ("b_s1_noise_vis_2.0", "b_s1"), ("b_s2_noise_vis_2.0", "b_s2"),
    ("b_nonda_noise_vis_2.0", "b_nonda"), ("b_noaghm_noise_vis_2.0", "b_noaghm"),
    ("b_noaghm_noise_vis_2.0", "b_noaghm_drop_vis"),
    ("b_s0_noise_vis_2.0", "seatrack_noise_vis_2.0"),
    ("b_s0_drop_vis", "seatrack_drop_vis"),
    ("ft_drop_vis", "seatrack_drop_vis"),
    ("b_pretest", "ft"), ("b_pretest", "b_s0"),
    # extra contrasts for the stress-test ablation
    ("b_s0_noise_vis_2.0", "b_nonda_noise_vis_2.0"),
    ("b_s0_noise_vis_2.0", "b_noaghm_noise_vis_2.0"),
    ("b_nonda_noise_vis_2.0", "ft_noise_vis_2.0"),
    ("b_noaghm_noise_vis_2.0", "ft_noise_vis_2.0"),
    ("b_s0_noise_vis_2.0", "b_s1_noise_vis_2.0"),
    ("b_s1_noise_vis_2.0", "b_s2_noise_vis_2.0"),
    ("b_s1_noise_vis_2.0", "ft_noise_vis_2.0"),
    ("b_s2_noise_vis_2.0", "ft_noise_vis_2.0"),
    ("b_s1_noise_vis_2.0", "b_s1_drop_vis"),
    ("b_s1_drop_vis", "ft_drop_vis"),
    ("b_s0_noise_vis_1.0", "ft_noise_vis_1.0"),
    # --- Round-2 strengthening experiments ---
    # FT seeds under stress
    ("ft_s1_noise_vis_2.0", "ft_s1"), ("ft_s2_noise_vis_2.0", "ft_s2"),
    ("ft_s1_drop_vis", "ft_s1"), ("ft_s2_drop_vis", "ft_s2"),
    ("ft_s1_noise_vis_2.0", "ft_noise_vis_2.0"), ("ft_s2_noise_vis_2.0", "ft_noise_vis_2.0"),
    ("ft_s1_drop_vis", "ft_drop_vis"), ("ft_s2_drop_vis", "ft_drop_vis"),
    # Ours (full) vs FT seeds under stress
    ("b_s0_noise_vis_2.0", "ft_s1_noise_vis_2.0"), ("b_s0_noise_vis_2.0", "ft_s2_noise_vis_2.0"),
    ("b_s1_noise_vis_2.0", "ft_s1_noise_vis_2.0"), ("b_s1_noise_vis_2.0", "ft_s2_noise_vis_2.0"),
    ("b_s2_noise_vis_2.0", "ft_s1_noise_vis_2.0"), ("b_s2_noise_vis_2.0", "ft_s2_noise_vis_2.0"),
    ("b_s0_drop_vis", "ft_s1_drop_vis"), ("b_s0_drop_vis", "ft_s2_drop_vis"),
    ("b_s1_drop_vis", "ft_s1_drop_vis"), ("b_s1_drop_vis", "ft_s2_drop_vis"),
    ("b_s2_drop_vis", "ft_s1_drop_vis"), ("b_s2_drop_vis", "ft_s2_drop_vis"),
    ("b_s2_drop_vis", "b_s2"),
    # w/o NFRG across seeds
    ("b_s1_nogate", "b_s1"), ("b_s2_nogate", "b_s2"),
    ("b_s1_nogate_noise_vis_2.0", "b_s1_noise_vis_2.0"), ("b_s2_nogate_noise_vis_2.0", "b_s2_noise_vis_2.0"),
    ("b_s1_nogate_drop_vis", "b_s1_drop_vis"), ("b_s2_nogate_drop_vis", "b_s2_drop_vis"),
    ("b_s1_nogate_noise_vis_2.0", "b_s1_nogate"), ("b_s2_nogate_noise_vis_2.0", "b_s2_nogate"),
    ("b_s1_nogate_drop_vis", "b_s1_nogate"), ("b_s2_nogate_drop_vis", "b_s2_nogate"),
    # realistic degradations: Ours vs SEATrack / FT / w/o NFRG
    ("b_s0_gamma_vis_4.0", "seatrack_gamma_vis_4.0"), ("b_s0_gamma_vis_4.0", "ft_s1_gamma_vis_4.0"),
    ("b_s0_gamma_vis_4.0", "b_s0_nogate_gamma_vis_4.0"), ("b_s0_gamma_vis_4.0", "b_s0"),
    ("b_s0_poisson_vis_8", "seatrack_poisson_vis_8"), ("b_s0_poisson_vis_8", "ft_s1_poisson_vis_8"),
    ("b_s0_poisson_vis_8", "b_s0_nogate_poisson_vis_8"), ("b_s0_poisson_vis_8", "b_s0"),
    ("b_s0_lowlight_vis", "seatrack_lowlight_vis"), ("b_s0_lowlight_vis", "ft_s1_lowlight_vis"),
    ("b_s0_lowlight_vis", "b_s0_nogate_lowlight_vis"), ("b_s0_lowlight_vis", "b_s0"),
    ("ft_s1_gamma_vis_4.0", "seatrack_gamma_vis_4.0"), ("ft_s1_gamma_vis_4.0", "ft_s1"),
    ("ft_s1_poisson_vis_8", "seatrack_poisson_vis_8"), ("ft_s1_poisson_vis_8", "ft_s1"),
    ("ft_s1_lowlight_vis", "seatrack_lowlight_vis"), ("ft_s1_lowlight_vis", "ft_s1"),
    ("b_s0_nogate_gamma_vis_4.0", "seatrack_gamma_vis_4.0"),
    ("b_s0_nogate_poisson_vis_8", "seatrack_poisson_vis_8"),
    ("b_s0_nogate_lowlight_vis", "seatrack_lowlight_vis"),
    # FT + NFRG minimal recipe
    ("ft_nfrg", "ft"), ("ft_nfrg", "b_s0"),
    ("ft_nfrg_noise_vis_2.0", "ft_noise_vis_2.0"), ("ft_nfrg_noise_vis_2.0", "b_s0_noise_vis_2.0"),
    ("ft_nfrg_noise_vis_2.0", "ft_nfrg"),
    ("ft_nfrg_drop_vis", "ft_drop_vis"), ("ft_nfrg_drop_vis", "b_s0_drop_vis"),
    ("ft_nfrg_drop_vis", "ft_nfrg"),
    ("ft_nfrg_lowlight_vis", "ft_s1_lowlight_vis"), ("ft_nfrg_lowlight_vis", "b_s0_lowlight_vis"),
    ("ft_nfrg_lowlight_vis", "ft_nfrg"),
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
        if per:
            out[v] = per
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=str(ROOT / "planb_metrics.json"))
    args = ap.parse_args()
    data = collect()
    seqs = sorted(set.intersection(*[set(v) for v in data.values()]))
    print("variants:", list(data), " common sequences:", len(seqs))
    print("\n=== mean over %d sequences ===" % len(seqs))
    print("%-24s" % "variant" + "".join("%9s" % k[:9] for k in KEYS))
    for v in data:
        print("%-24s" % v + "".join("%9.4f" % np.mean([data[v][s][k] for s in seqs]) for k in KEYS))

    # seed means
    for name, vs in [("FT", ["ft", "ft_s1", "ft_s2"]), ("Full", ["b_s0", "b_s1", "b_s2"])]:
        if all(v in data for v in vs):
            per_seed = [np.mean([data[v][s]["SR_AUC"] for s in seqs]) for v in vs]
            print("%s seeds SR_AUC: %s mean=%.4f std=%.4f" % (name, ["%.4f" % x for x in per_seed], np.mean(per_seed), np.std(per_seed, ddof=1)))

    print("\n=== paired Wilcoxon (two-sided), n=%d ===" % len(seqs))
    rows = []
    for a, b in PAIRS:
        if a not in data or b not in data:
            continue
        for k in ["SR_AUC", "PR@20"]:
            xa = np.array([data[a][s][k] for s in seqs])
            xb = np.array([data[b][s][k] for s in seqs])
            d = xa - xb
            try:
                r = wilcoxon(xa, xb, zero_method="wilcox", alternative="two-sided")
                stat, p = float(r.statistic), float(r.pvalue)
            except Exception:
                stat, p = 0.0, 1.0
            row = dict(a=a, b=b, metric=k, mean_a=float(xa.mean()), mean_b=float(xb.mean()),
                       diff=float(d.mean()), n_better=int((d > 0).sum()), n_worse=int((d < 0).sum()),
                       W=stat, p=p)
            rows.append(row)
            print("%-28s vs %-26s %-6s diff=%+.4f  better/worse=%2d/%-2d  W=%7.1f p=%.4g" % (
                a, b, k, d.mean(), (d > 0).sum(), (d < 0).sum(), stat, p))
    Path(args.json).write_text(json.dumps({"per_sequence": data, "tests": rows}, indent=1))


if __name__ == "__main__":
    main()
