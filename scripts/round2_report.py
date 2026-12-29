"""Summary of the round-2 strengthening experiments (items 1-6).

Reads SEATrack result files, evaluates per-sequence metrics with
eval_not156.evaluate_one and writes round2_report.txt / round2_metrics.json.

Usage:  python round2_report.py
"""
import json
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon, spearmanr

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from eval_not156 import evaluate_one  # noqa: E402

WS = Path(os.environ.get("NOT156_WS", str(ROOT / "SEATrack" / "RGBT_workspace")))
GT = Path(os.environ.get("NOT156_DIR", str(ROOT / "NOT156_test_lasher")))
KEYS = ["SR_AUC", "PR@20", "PR@0.05", "PR@0.1", "SR@0.5", "mean_iou"]

GROUPS = {
    "FT clean": ["ft", "ft_s1", "ft_s2"],
    "FT noise2.0": ["ft_noise_vis_2.0", "ft_s1_noise_vis_2.0", "ft_s2_noise_vis_2.0"],
    "FT drop_vis": ["ft_drop_vis", "ft_s1_drop_vis", "ft_s2_drop_vis"],
    "Full clean": ["b_s0", "b_s1", "b_s2"],
    "Full noise2.0": ["b_s0_noise_vis_2.0", "b_s1_noise_vis_2.0", "b_s2_noise_vis_2.0"],
    "Full drop_vis": ["b_s0_drop_vis", "b_s1_drop_vis", "b_s2_drop_vis"],
    "w/o NFRG clean": ["b_s0_nogate", "b_s1_nogate", "b_s2_nogate"],
    "w/o NFRG noise2.0": ["b_s0_nogate_noise_vis_2.0", "b_s1_nogate_noise_vis_2.0",
                          "b_s2_nogate_noise_vis_2.0"],
    "w/o NFRG drop_vis": ["b_s0_nogate_drop_vis", "b_s1_nogate_drop_vis",
                          "b_s2_nogate_drop_vis"],
}

SINGLE = [
    # realistic degradations
    "seatrack_gamma_vis_4.0", "seatrack_poisson_vis_8", "seatrack_lowlight_vis",
    "ft_s1_gamma_vis_4.0", "ft_s1_poisson_vis_8", "ft_s1_lowlight_vis",
    "b_s0_gamma_vis_4.0", "b_s0_poisson_vis_8", "b_s0_lowlight_vis",
    "b_s0_nogate_gamma_vis_4.0", "b_s0_nogate_poisson_vis_8",
    "b_s0_nogate_lowlight_vis",
    # FT + NFRG minimal recipe
    "ft_nfrg", "ft_nfrg_noise_vis_2.0", "ft_nfrg_drop_vis", "ft_nfrg_lowlight_vis",
    # references
    "seatrack", "ft", "ft_s1", "b_s0", "b_s0_noise_vis_2.0", "b_s0_drop_vis",
]

PAIRS = [
    # realistic degradations
    ("b_s0_gamma_vis_4.0", "seatrack_gamma_vis_4.0"), ("b_s0_gamma_vis_4.0", "ft_s1_gamma_vis_4.0"),
    ("b_s0_gamma_vis_4.0", "b_s0_nogate_gamma_vis_4.0"),
    ("b_s0_poisson_vis_8", "seatrack_poisson_vis_8"), ("b_s0_poisson_vis_8", "ft_s1_poisson_vis_8"),
    ("b_s0_poisson_vis_8", "b_s0_nogate_poisson_vis_8"),
    ("b_s0_lowlight_vis", "seatrack_lowlight_vis"), ("b_s0_lowlight_vis", "ft_s1_lowlight_vis"),
    ("b_s0_lowlight_vis", "b_s0_nogate_lowlight_vis"),
    ("b_s0_nogate_lowlight_vis", "seatrack_lowlight_vis"),
    # FT + NFRG
    ("ft_nfrg", "ft"), ("ft_nfrg", "b_s0"),
    ("ft_nfrg_noise_vis_2.0", "ft_noise_vis_2.0"), ("ft_nfrg_noise_vis_2.0", "b_s0_noise_vis_2.0"),
    ("ft_nfrg_noise_vis_2.0", "ft_nfrg"),
    ("ft_nfrg_drop_vis", "ft_drop_vis"), ("ft_nfrg_drop_vis", "ft_nfrg"),
    ("ft_nfrg_lowlight_vis", "ft_s1_lowlight_vis"), ("ft_nfrg_lowlight_vis", "b_s0_lowlight_vis"),
    ("ft_nfrg_lowlight_vis", "ft_nfrg"),
]


def load(variant):
    d = WS / variant / "NOT156"
    per = {}
    if not d.is_dir():
        return per
    for f in sorted(d.glob("*.txt")):
        g = GT / f.stem / "visible.txt"
        if not g.exists():
            continue
        r = evaluate_one(g, f)
        if r is not None:
            per[f.stem] = {k: r[k] for k in KEYS}
    return per


def fmt(v):
    return "  ".join("%s=%.4f" % (k, np.mean([v[s][k] for s in v])) for k in KEYS)


def paired(data, a, b, seqs, metric="SR_AUC"):
    if a not in data or b not in data:
        return None
    xa = np.array([data[a][s][metric] for s in seqs])
    xb = np.array([data[b][s][metric] for s in seqs])
    d = xa - xb
    try:
        r = wilcoxon(xa, xb, zero_method="wilcox", alternative="two-sided")
        p = float(r.pvalue)
    except Exception:
        p = 1.0
    return dict(diff=float(d.mean()), better=int((d > 0).sum()), worse=int((d < 0).sum()), p=p)


def main():
    all_vars = sorted({v for vs in GROUPS.values() for v in vs} | set(SINGLE))
    data = {}
    for v in all_vars:
        per = load(v)
        if per:
            data[v] = per
    full = [v for v in data.values() if len(v) >= 45]
    seqs = sorted(set.intersection(*[set(v) for v in full])) if full else []
    out = {"seqs": len(seqs), "variants": {}, "seed_groups": {}, "pairs": []}
    lines = []
    lines.append("common sequences: %d" % len(seqs))
    lines.append("")
    lines.append("=== single variants (mean over %d sequences) ===" % len(seqs))
    for v in SINGLE:
        if v not in data:
            lines.append("%-28s MISSING" % v)
            continue
        ss = [s for s in seqs if s in data[v]]
        m = {k: float(np.mean([data[v][s][k] for s in ss])) for k in KEYS}
        out["variants"][v] = m
        lines.append("%-28s " % v + " ".join("%s=%.4f" % (k, m[k]) for k in KEYS))
    lines.append("")
    lines.append("=== seed groups (mean +/- std over available seeds) ===")
    for g, vs in GROUPS.items():
        vs = [v for v in vs if v in data and len(data[v]) >= 45]
        if len(vs) < len(GROUPS[g]):
            lines.append("%-18s MISSING (have %d/%d)" % (g, len(vs), len(GROUPS[g])))
            continue
        gs = sorted(set.intersection(*[set(data[v]) for v in vs]))
        per_seed = [float(np.mean([data[v][s]["SR_AUC"] for s in gs])) for v in vs]
        std = float(np.std(per_seed, ddof=1)) if len(vs) > 1 else None
        out["seed_groups"][g] = {"seeds": vs, "per_seed_SR_AUC": per_seed,
                                 "mean": float(np.mean(per_seed)), "std": std}
        lines.append("%-18s seeds=%s mean=%.4f std=%s" % (
            g, ["%.4f" % x for x in per_seed], np.mean(per_seed),
            ("%.4f" % std) if std is not None else "na"))
    lines.append("")
    lines.append("=== paired Wilcoxon (two-sided, n=%d); SR_AUC / PR@20 ===" % len(seqs))
    for a, b in PAIRS:
        if a not in data or b not in data:
            lines.append("%-30s vs %-28s MISSING" % (a, b))
            continue
        ps = [s for s in seqs if s in data[a] and s in data[b]]
        if len(ps) < 45:
            lines.append("%-30s vs %-28s MISSING" % (a, b))
            continue
        r1 = paired(data, a, b, ps, "SR_AUC")
        r2 = paired(data, a, b, ps, "PR@20")
        row = dict(a=a, b=b, SR_AUC=r1, PR20=r2)
        out["pairs"].append(row)
        lines.append("%-30s vs %-28s SR_AUC %+.4f (%d/%d p=%.3g) | PR@20 %+.4f (%d/%d p=%.3g)" % (
            a, b, r1["diff"], r1["better"], r1["worse"], r1["p"],
            r2["diff"], r2["better"], r2["worse"], r2["p"]))

    # aggregated multi-seed comparison: mean over seeds of per-sequence averages
    lines.append("")
    lines.append("=== multi-seed pooled per-sequence test: mean over 3 seeds (SR_AUC) ===")
    def pooled(vs):
        vs = [v for v in vs if v in data]
        return {s: float(np.mean([data[v][s]["SR_AUC"] for v in vs])) for s in seqs}
    for name, ga, gb in [
        ("Full vs FT clean", "Full clean", "FT clean"),
        ("Full vs FT noise2.0", "Full noise2.0", "FT noise2.0"),
        ("Full vs FT drop_vis", "Full drop_vis", "FT drop_vis"),
        ("Full vs w/o NFRG noise2.0", "Full noise2.0", "w/o NFRG noise2.0"),
        ("Full vs w/o NFRG drop_vis", "Full drop_vis", "w/o NFRG drop_vis"),
        ("w/o NFRG vs FT noise2.0", "w/o NFRG noise2.0", "FT noise2.0"),
        ("w/o NFRG vs FT drop_vis", "w/o NFRG drop_vis", "FT drop_vis"),
    ]:
        va = [v for v in GROUPS[ga] if v in data and len(data[v]) >= 45]
        vb = [v for v in GROUPS[gb] if v in data and len(data[v]) >= 45]
        if len(va) < len(GROUPS[ga]) or len(vb) < len(GROUPS[gb]):
            lines.append("%-28s MISSING" % name)
            continue
        ps = sorted(set.intersection(*[set(data[v]) for v in va + vb]))
        pa = {s: float(np.mean([data[v][s]["SR_AUC"] for v in va])) for s in ps}
        pb = {s: float(np.mean([data[v][s]["SR_AUC"] for v in vb])) for s in ps}
        xa = np.array([pa[s] for s in ps]); xb = np.array([pb[s] for s in ps])
        d = xa - xb
        try:
            p = float(wilcoxon(xa, xb, alternative="two-sided").pvalue)
        except Exception:
            p = 1.0
        out.setdefault("pooled_pairs", []).append(
            dict(name=name, diff=float(d.mean()), better=int((d > 0).sum()),
                 worse=int((d < 0).sum()), p=p))
        lines.append("%-28s diff=%+.4f better/worse=%d/%d p=%.3g" % (
            name, d.mean(), (d > 0).sum(), (d < 0).sum(), p))

    # RGBT234 zero-shot
    rgb_gt = ROOT / "data_rgbt234"
    if rgb_gt.exists():
        lines.append("")
        lines.append("=== RGBT234 zero-shot (234 sequences) ===")
        rgb = {}
        for v in ["rgbt234_base", "rgbt234_b_s0"]:
            d = WS / v / "RGBT234"
            ms = []
            for s in sorted(rgb_gt.iterdir()):
                if not s.is_dir():
                    continue
                f = d / (s.name + ".txt")
                if f.exists():
                    r = evaluate_one(s / "visible.txt", f)
                    if r is not None:
                        ms.append(r)
            if ms:
                m = {k: float(np.mean([r[k] for r in ms])) for k in KEYS}
                rgb[v] = {"n": len(ms), "n_frames": int(sum(r["n_frames"] for r in ms)), **m}
                lines.append("%-14s n=%d frames=%d " % (v, len(ms), rgb[v]["n_frames"]) +
                             " ".join("%s=%.4f" % (k, m[k]) for k in KEYS))
        out["rgbt234"] = rgb

    (ROOT / "round2_report.txt").write_text("\n".join(lines) + "\n")
    (ROOT / "round2_metrics.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

