"""Derived tables for the Plan-B manuscript (prints plain text)."""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from eval_not156 import evaluate_one  # noqa: E402

WS = Path(os.environ.get("NOT156_WS", str(ROOT / "SEATrack" / "RGBT_workspace")))
if not WS.exists():
    WS = Path(os.environ.get("NOT156_WS", "./RGBT_workspace"))
GT = Path(os.environ.get("NOT156_DIR", str(ROOT / "NOT156_test_lasher")))
if not GT.exists():
    GT = Path(os.environ.get("NOT156_DIR", "./data/NOT156_test"))
_attr = Path(os.environ.get("NOT156_ATTR_JSON", str(ROOT / "not156_attributes.json")))
if not _attr.exists():
    _attr = Path(os.environ.get("NOT156_ATTR_JSON", "./not156_attributes.json"))
ATTR = json.loads(_attr.read_text(encoding="utf-8"))
KEYS = ["SR_AUC", "PR@20", "PR@0.05", "PR@0.1", "SR@0.5", "mean_iou"]


def load(v):
    d = WS / v / "NOT156"
    out = {}
    for f in sorted(d.glob("*.txt")):
        g = GT / f.stem / "visible.txt"
        r = evaluate_one(g, f)
        if r is not None:
            out[f.stem] = r
    return out


def mean_seed(vs, k="SR_AUC"):
    ms = [np.mean([load(v)[s][k] for s in load(v)]) for v in vs]
    return np.mean(ms), np.std(ms, ddof=1), ms


data = {v: load(v) for v in [
    "seatrack", "ft", "ft_s1", "ft_s2", "b_s0", "b_s1", "b_s2", "b_nonda", "b_noaghm",
    "b_s0_noise_vis_2.0", "b_s0_noise_vis_1.0", "b_s0_drop_vis", "b_s0_drop_tir",
    "b_s0_nogate", "b_s0_nogate_noise_vis_2.0", "b_s0_nogate_drop_vis",
    "b_s1_noise_vis_2.0", "b_s2_noise_vis_2.0", "b_s1_drop_vis", "b_nonda_noise_vis_2.0",
    "b_noaghm_noise_vis_2.0", "ft_noise_vis_2.0", "ft_drop_vis", "seatrack_drop_vis",
    "seatrack_noise_vis_2.0", "seatrack_drop_tir", "qmr"]}
seqs = sorted(data["b_s0"])

print("=== seed aggregates ===")
for name, vs in [("FT", ["ft", "ft_s1", "ft_s2"]), ("Full", ["b_s0", "b_s1", "b_s2"])]:
    for k in KEYS:
        m, s, ms = mean_seed(vs, k)
        print(f"{name:<5} {k:<9} mean={m:.4f} std={s:.4f}  seeds={['%.4f' % x for x in ms]}")
m, s, ms = mean_seed(["b_s0_noise_vis_2.0", "b_s1_noise_vis_2.0", "b_s2_noise_vis_2.0"])
print(f"Full noise2 SR_AUC mean={m:.4f} std={s:.4f} seeds={['%.4f' % x for x in ms]}")
for k in ["PR@20"]:
    m, s, ms = mean_seed(["b_s0_noise_vis_2.0", "b_s1_noise_vis_2.0", "b_s2_noise_vis_2.0"], k)
    print(f"Full noise2 {k} mean={m:.4f} std={s:.4f} seeds={['%.4f' % x for x in ms]}")

print("\n=== clean->noise2 degradation ===")
for c, n in [("b_s0", "b_s0_noise_vis_2.0"), ("b_s1", "b_s1_noise_vis_2.0"), ("b_s2", "b_s2_noise_vis_2.0"),
             ("ft", "ft_noise_vis_2.0"), ("b_s0_nogate", "b_s0_nogate_noise_vis_2.0"),
             ("seatrack", "seatrack_noise_vis_2.0"), ("b_nonda", "b_nonda_noise_vis_2.0"),
             ("b_noaghm", "b_noaghm_noise_vis_2.0")]:
    c_m = np.mean([data[c][s]["SR_AUC"] for s in seqs]); n_m = np.mean([data[n][s]["SR_AUC"] for s in seqs])
    print(f"{c:<14} clean={c_m:.4f} noise2={n_m:.4f} drop={n_m-c_m:+.4f} retention={100*n_m/c_m:.1f}%")
print("clean->noise1 (b_s0):", round(np.mean([data['b_s0_noise_vis_1.0'][s]['SR_AUC'] for s in seqs]) - np.mean([data['b_s0'][s]['SR_AUC'] for s in seqs]), 4))
print("clean->drop_vis (b_s0):", round(np.mean([data['b_s0_drop_vis'][s]['SR_AUC'] for s in seqs]) - np.mean([data['b_s0'][s]['SR_AUC'] for s in seqs]), 4))


def pair(a, b, k="SR_AUC"):
    xa = np.array([data[a][s][k] for s in seqs]); xb = np.array([data[b][s][k] for s in seqs]); d = xa - xb
    r = wilcoxon(xa, xb, zero_method="wilcox", alternative="two-sided")
    print(f"{a:<26} vs {b:<26} {k:<6} diff={d.mean():+.4f} {int((d>0).sum())}/{int((d<0).sum())} p={r.pvalue:.4g}")


print("\n=== extra paired tests ===")
pair("b_s0_drop_vis", "ft_drop_vis")
pair("b_s0_drop_vis", "seatrack_drop_vis")
pair("b_s0_drop_vis", "b_s0_noise_vis_1.0")
pair("b_s0_drop_tir", "seatrack_drop_tir")
pair("b_s0", "ft")
for a, b in [("b_s0_noise_vis_2.0", "ft_noise_vis_2.0"), ("b_s0_noise_vis_2.0", "b_s0"), ("b_s0_drop_vis", "b_s0"),
             ("b_s0_noise_vis_2.0", "seatrack_noise_vis_2.0")]:
    pair(a, b)
pair("b_s0_noise_vis_2.0", "b_nonda_noise_vis_2.0")
pair("b_s0_noise_vis_2.0", "b_noaghm_noise_vis_2.0")
print("\n=== attribute table (SR_AUC) ===")
print("attr | n | seatrack | ft | b_s0 | dFT | ft_n2 | b_s0_n2 | dn2")
attrs = sorted({a for v in ATTR["test"].values() for a in v})
rows = []
for a in attrs:
    ss = [s for s in seqs if a in ATTR["test"].get(s, [])]
    if not ss:
        continue
    def m(v):
        return np.mean([data[v][s]["SR_AUC"] for s in ss])
    rows.append((a, len(ss), m("seatrack"), m("ft"), m("b_s0"), m("b_s0") - m("ft"),
                 m("ft_noise_vis_2.0"), m("b_s0_noise_vis_2.0"), m("b_s0_noise_vis_2.0") - m("ft_noise_vis_2.0")))
for r in rows:
    print(f"{r[0]:<28} {r[1]:>2} {r[2]:.4f} {r[3]:.4f} {r[4]:.4f} {r[5]:+.4f} {r[6]:.4f} {r[7]:.4f} {r[8]:+.4f}")
print("MEAN", len(rows), np.mean([r[2] for r in rows]).round(4), np.mean([r[3] for r in rows]).round(4),
      np.mean([r[4] for r in rows]).round(4), np.mean([r[5] for r in rows]).round(4),
      np.mean([r[6] for r in rows]).round(4), np.mean([r[7] for r in rows]).round(4), np.mean([r[8] for r in rows]).round(4))