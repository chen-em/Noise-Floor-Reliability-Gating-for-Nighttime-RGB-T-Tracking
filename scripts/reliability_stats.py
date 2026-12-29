"""Frame-level validation of the closed-form reliability gate (NFRG) on NOT-156.

For every 5th test frame of the 50 sequences, the visible stream is left clean
or corrupted (white noise sigma=1/2, gamma 4.0, Poisson 8, gamma+Poisson) and
the gate statistics are recorded: Immerkaer noise floor sigma_hat, pooled
structure energy S, SNR factor, exposure factor, visible reliability u_v and
thermal reliability u_t.  Also correlates the per-sequence median clean u_v
with how much the tracker loses when the visible stream is removed.

Usage: python reliability_stats.py
Writes reliability_stats.txt and reliability_metrics.json next to this file.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
for _p in (ROOT, ROOT / "SEATrack", ROOT.parent):
    if (_p / "lib" / "models" / "layers" / "reliability_head.py").exists():
        sys.path.insert(0, str(_p))
        break
from lib.models.layers.reliability_head import (  # noqa: E402
    ReliabilityGate, noise_floor_estimate, structure_energy, thermal_contrast,
    _BLACK, _RANGE, _KAPPA, _DARK0, _CONTRAST0, _EPS,
)

NOT156 = Path(os.environ.get("NOT156_DIR", str(ROOT / "NOT156_test_lasher")))
if not NOT156.exists():
    NOT156 = Path(os.environ.get("NOT156_DIR", "./data/NOT156_test"))
METRICS = Path(os.environ.get("PLANB_METRICS", str(ROOT / "planb_metrics.json")))
if not METRICS.exists():
    METRICS = Path(os.environ.get("PLANB_METRICS", "./planb_metrics.json"))
STEP = int(os.environ.get("REL_STATS_STEP", "5"))

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

MODES = ["clean", "noise_vis_1.0", "noise_vis_2.0", "gamma_vis_4.0", "poisson_vis_8", "lowlight_vis"]


def corrupt(t, mode, seed):
    """t: (1,6,H,W) normalized tensor; identical math to the tracker ablation."""
    t = t.clone()
    g = torch.Generator(device=t.device)
    g.manual_seed(1234 + int(seed))
    if mode == "clean":
        return t
    if mode.startswith("noise_vis_"):
        sigma = float(mode.split("_")[-1])
        t[:, :3] += sigma * torch.randn(t[:, :3].shape, generator=g, dtype=t.dtype)
        return t
    if mode.startswith("gamma_vis_") or mode.startswith("poisson_vis_") or mode == "lowlight_vis":
        p = (t[:, :3] * STD + MEAN).clamp(0.0, 1.0)
        if mode.startswith("gamma_vis_"):
            p = p.pow(float(mode.split("_")[-1]))
        elif mode.startswith("poisson_vis_"):
            n_ph = float(mode.split("_")[-1])
            p = torch.poisson(p * n_ph, generator=g) / n_ph
        elif mode == "lowlight_vis":
            p = p.pow(4.0)
            p = torch.poisson(p * 8.0, generator=g) / 8.0
        p = p.clamp(0.0, 1.0)
        t[:, :3] = (p - MEAN) / STD
    return t


def gate_stats(x):
    x = x.float()
    lum_v = x[:, :3].mean(dim=1, keepdim=True)
    lum_t = x[:, 3:].mean(dim=1, keepdim=True)
    sigma = noise_floor_estimate(lum_v)
    s = structure_energy(lum_v)
    u_snr = s * s / (s * s + (_KAPPA * sigma) ** 2 + _EPS)
    d = ((lum_v.mean(dim=(1, 2, 3)) - _BLACK) / _RANGE).clamp(0.0, 1.0)
    u_exp = d / (d + _DARK0)
    u_vis = u_snr * u_exp
    c = thermal_contrast(lum_t)
    u_t = c / (c + _CONTRAST0)
    return {
        "sigma": float(sigma[0]), "S": float(s[0]), "u_snr": float(u_snr[0]),
        "d": float(d[0]), "u_exp": float(u_exp[0]), "u_vis": float(u_vis[0]),
        "u_t": float(u_t[0]),
    }


def main():
    import cv2

    torch.set_num_threads(4)
    seqs = sorted([d.name for d in NOT156.iterdir() if d.is_dir()])
    per = {m: [] for m in MODES}
    per_seq = {m: {} for m in MODES}
    n_frames = 0
    for seq in seqs:
        vis_dir = NOT156 / seq / "visible"
        tir_dir = NOT156 / seq / "infrared"
        vis_files = sorted([p for p in vis_dir.iterdir() if p.suffix.lower() in (".jpg", ".png", ".bmp")])
        tir_files = sorted([p for p in tir_dir.iterdir() if p.suffix.lower() in (".jpg", ".png", ".bmp")])
        n = min(len(vis_files), len(tir_files))
        buf = {m: [] for m in MODES}
        for k in range(0, n, STEP):
            rgb = cv2.cvtColor(cv2.imread(str(vis_files[k])), cv2.COLOR_BGR2RGB)
            tir = cv2.imread(str(tir_files[k]), cv2.IMREAD_GRAYSCALE)
            rgb = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            tir = cv2.resize(tir, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            x = np.concatenate([rgb, np.repeat(tir[:, :, None], 3, axis=2)], axis=2)  # H,W,6
            x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float()
            x[:, :3] = (x[:, :3] - MEAN) / STD
            x[:, 3:] = (x[:, 3:] - MEAN) / STD
            for m in MODES:
                st = gate_stats(corrupt(x, m, k))
                st["seq"] = seq
                buf[m].append(st["u_vis"])
                per[m].append(st)
            n_frames += 1
        for m in MODES:
            per_seq[m][seq] = float(np.median(buf[m])) if buf[m] else float("nan")

    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    ps = metrics["per_sequence"]
    ours = ps.get("b_s0", {})
    ours_drop = ps.get("b_s0_drop_vis", {})
    loss = {s: ours[s]["SR_AUC"] - ours_drop[s]["SR_AUC"] for s in ours if s in ours_drop}
    common = [s for s in seqs if s in loss]

    out = []
    out.append(f"Frames sampled: {n_frames} ({len(seqs)} sequences, every {STEP}th frame)")
    out.append("")
    out.append(f"{'mode':<16} {'u_vis med [q25,q75]':<26} {'u_vis<0.1':>9} {'u_t med':>8} "
               f"{'u_snr med':>10} {'u_exp med':>10} {'sigma med':>10} {'S med':>8}")
    summary = {}
    for m in MODES:
        arr = {k: np.array([r[k] for r in per[m]]) for k in ("u_vis", "u_snr", "u_exp", "u_t", "sigma", "S", "d")}
        u = arr["u_vis"]
        q25, q50, q75 = np.percentile(u, [25, 50, 75])
        frac = float((u < 0.1).mean())
        out.append(f"{m:<16} {q50:6.3f} [{q25:5.3f},{q75:5.3f}]      {frac:8.1%} "
                   f"{np.median(arr['u_t']):8.3f} {np.median(arr['u_snr']):10.3f} "
                   f"{np.median(arr['u_exp']):10.3f} {np.median(arr['sigma']):10.4f} {np.median(arr['S']):8.4f}")
        summary[m] = {
            "u_vis_median": float(q50), "u_vis_q25": float(q25), "u_vis_q75": float(q75),
            "frac_below_0.1": frac, "u_t_median": float(np.median(arr["u_t"])),
            "u_snr_median": float(np.median(arr["u_snr"])), "u_exp_median": float(np.median(arr["u_exp"])),
            "sigma_median": float(np.median(arr["sigma"])), "S_median": float(np.median(arr["S"])),
            "d_median": float(np.median(arr["d"])),
        }

    out.append("")
    out.append("Spearman correlation across 50 sequences: median clean u_vis vs SR_AUC loss when visible is removed (b_s0 clean - b_s0 drop_vis)")
    x = np.array([per_seq["clean"][s] for s in common])
    y = np.array([loss[s] for s in common])
    rho, p = spearmanr(x, y)
    out.append(f"  rho = {rho:+.3f}  p = {p:.3g}  (n={len(common)})")
    summary["corr_clean_uvis_vs_visible_loss"] = {"rho": float(rho), "p": float(p), "n": len(common)}
    # also correlation with clean SR_AUC and with u_vis under lowlight
    y2 = np.array([ours[s]["SR_AUC"] for s in common])
    rho2, p2 = spearmanr(x, y2)
    out.append(f"  (for reference) median clean u_vis vs clean SR_AUC: rho = {rho2:+.3f} p = {p2:.3g}")
    summary["corr_clean_uvis_vs_clean_srauc"] = {"rho": float(rho2), "p": float(p2), "n": len(common)}
    xl = np.array([per_seq["lowlight_vis"][s] for s in common])
    rho3, p3 = spearmanr(xl, y)
    out.append(f"  median lowlight_vis u_vis vs visible-removal loss: rho = {rho3:+.3f} p = {p3:.3g}")
    summary["corr_lowlight_uvis_vs_visible_loss"] = {"rho": float(rho3), "p": float(p3), "n": len(common)}

    out.append("")
    out.append("Per-sequence median clean u_vis (sorted):")
    order = sorted(common, key=lambda s: per_seq["clean"][s])
    out.append("  " + ", ".join(f"{s}:{per_seq['clean'][s]:.3f}" for s in order))

    text = "\n".join(out)
    (ROOT / "reliability_stats.txt").write_text(text, encoding="utf-8")
    (ROOT / "reliability_metrics.json").write_text(json.dumps({
        "summary": summary, "per_seq_median_uvis": per_seq,
    }, indent=1), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()