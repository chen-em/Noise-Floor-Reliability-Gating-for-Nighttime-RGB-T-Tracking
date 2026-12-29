"""Stratified summary of the inference-time modality ablation.

Reads per_sequence_metrics.json (written by paired_stats.py), groups the 50
test sequences by challenge attribute (not156_attributes.json, split 'test')
and prints mean SR_AUC / PR@20 per stratum for the requested variants.

Usage:
    python modality_strata.py variantA variantB ...
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
PER_SEQ = os.path.join(ROOT, "per_sequence_metrics.json")
ATTRS = os.path.join(ROOT, "not156_attributes.json")

STRATA = [
    ("All", None),
    ("Thermal Crossover", "Thermal Crossover"),
    ("Thermal Variation", "Thermal Variation"),
    ("Illumination Variation", "Illumination Variation"),
    ("High Illum. Overexp.", "High Illumination Overexposure"),
    ("Noise", "Noise"),
    ("Background Clutter", "Background Clutter"),
]


def main():
    variants = sys.argv[1:]
    per_seq = json.load(open(PER_SEQ))["per_sequence"]
    attrs = json.load(open(ATTRS))["test"]
    seqs = sorted(set(per_seq[variants[0]]) & set(attrs))
    print(f"sequences: {len(seqs)}")
    for metric in ("SR_AUC", "PR@20"):
        print(f"\n=== {metric} (mean over sequences in stratum) ===")
        hdr = f"{'stratum':24s} {'n':>3s} " + " ".join(f"{v[:22]:>22s}" for v in variants)
        print(hdr)
        for name, attr in STRATA:
            sel = [s for s in seqs if attr is None or attr in attrs[s]]
            row = f"{name:24s} {len(sel):3d} "
            for v in variants:
                vals = [per_seq[v][s][metric] for s in sel]
                row += f"{sum(vals) / len(vals):22.4f} "
            print(row)


if __name__ == "__main__":
    main()