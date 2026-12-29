"""
NOT-156 baseline evaluation (OTB-style PR / SR).

Computes:
  - PR@20px      : fraction of frames with center location error <= 20 pixels
  - PR@0.05/0.1  : normalized center error w.r.t. ground-truth diagonal
  - SR_AUC       : area under the success curve (IoU threshold 0 -> 1)
  - SR@0.5       : success rate at IoU >= 0.5

Results are read from SEATrack's RGBT_workspace/<variants>/NOT156/*.txt
Each result row is expected to be: x y w h (one row per frame).
"""
import argparse
import os
from pathlib import Path

import numpy as np


def iou(box_a, box_b):
    """IoU for xywh boxes, vectorized over N frames."""
    xa, ya, wa, ha = box_a[:, 0], box_a[:, 1], box_a[:, 2], box_a[:, 3]
    xb, yb, wb, hb = box_b[:, 0], box_b[:, 1], box_b[:, 2], box_b[:, 3]

    x1 = np.maximum(xa, xb)
    y1 = np.maximum(ya, yb)
    x2 = np.minimum(xa + wa, xb + wb)
    y2 = np.minimum(ya + ha, yb + hb)

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, wa) * np.maximum(0.0, ha)
    area_b = np.maximum(0.0, wb) * np.maximum(0.0, hb)
    union = area_a + area_b - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def evaluate_one(gt_file: Path, res_file: Path):
    gt = np.loadtxt(gt_file, delimiter=',')
    if gt.ndim == 1:
        gt = gt[None, :]

    pred = np.loadtxt(res_file)
    if pred.ndim == 1:
        pred = pred[None, :]

    n = min(len(gt), len(pred))
    gt, pred = gt[:n], pred[:n]

    # skip invalid ground-truth frames (common in OTB-style datasets)
    valid = (gt[:, 2] > 0) & (gt[:, 3] > 0) & np.isfinite(pred).all(axis=1)
    if valid.sum() == 0:
        return None
    gt, pred = gt[valid], pred[valid]

    ious = iou(pred, gt)

    # success curve with 0.05 threshold steps, OTB convention
    thresholds = np.linspace(0.0, 1.0, 21)
    succ_curve = np.array([(ious >= t).mean() for t in thresholds])
    auc = float(np.trapz(succ_curve, thresholds))

    # center location errors
    gt_cx = gt[:, 0] + gt[:, 2] / 2.0
    gt_cy = gt[:, 1] + gt[:, 3] / 2.0
    pr_cx = pred[:, 0] + pred[:, 2] / 2.0
    pr_cy = pred[:, 1] + pred[:, 3] / 2.0
    center_err = np.sqrt((pr_cx - gt_cx) ** 2 + (pr_cy - gt_cy) ** 2)

    gt_diag = np.sqrt(gt[:, 2] ** 2 + gt[:, 3] ** 2)
    norm_err = center_err / np.maximum(gt_diag, 1e-6)

    return {
        'name': res_file.stem,
        'n_frames': int(valid.sum()),
        'PR@20': float((center_err <= 20).mean()),
        'PR@0.05': float((norm_err <= 0.05).mean()),
        'PR@0.1': float((norm_err <= 0.1).mean()),
        'SR_AUC': auc,
        'SR@0.5': float((ious >= 0.5).mean()),
        'mean_iou': float(ious.mean()),
        'success_curve': succ_curve,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gt_dir', default=os.environ.get('NOT156_DIR', 'D:/DataMining/2026NOTFusion/NOT156_test_lasher'))
    ap.add_argument('--res_dir', default=os.environ.get('NOT156_RES_DIR', 'D:/DataMining/2026NOTFusion/SEATrack/RGBT_workspace/NOT156'))
    ap.add_argument('--per_seq', action='store_true', help='print per-sequence scores')
    args = ap.parse_args()

    res_dir = Path(args.res_dir)
    gt_dir = Path(args.gt_dir)

    records = []
    for res_file in sorted(res_dir.glob('*.txt')):
        gt_file = gt_dir / res_file.stem / 'visible.txt'
        if not gt_file.exists():
            print(f'[WARN] missing GT for {res_file.stem}')
            continue
        r = evaluate_one(gt_file, res_file)
        if r is not None:
            records.append(r)

    if not records:
        raise SystemExit('No result files evaluated.')

    keys = ['PR@20', 'PR@0.05', 'PR@0.1', 'SR_AUC', 'SR@0.5', 'mean_iou']
    print(f'Evaluated {len(records)} sequences, {sum(r["n_frames"] for r in records)} frames')
    print('-' * 78)
    print(f'{"metric":<10} ' + ' '.join(f'{k:>10}' for k in keys))
    print('mean_seq  ' + ' '.join(f'{np.mean([r[k] for r in records]):>10.4f}' for k in keys))

    # frame-weighted overall success curve
    total_frames = sum(r['n_frames'] for r in records)
    overall_curve = sum(r['success_curve'] * r['n_frames'] for r in records) / total_frames
    thresholds = np.linspace(0.0, 1.0, 21)
    print(f'frame_AUC  {np.trapz(overall_curve, thresholds):>10.4f}')

    if args.per_seq:
        print('-' * 78)
        for r in records:
            print(f'{r["name"]:<22} ' + ' '.join(f'{r[k]:>10.4f}' for k in keys))


if __name__ == '__main__':
    main()
