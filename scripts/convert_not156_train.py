"""
Convert NOT-156 TRAIN split (OTB format) into SEATrack training layout.

Source : NOT156_train_raw/NOT156_train/<seq>/
           channel/   : 000001ll.jpg ... (low-light visible)
           channel2/  : 000001t.jpg  ... (thermal)
           groundtruth_rect.txt
Target : NOT156_train_lasher/<seq>/
           visible/    : 000000.jpg ... (0-based, contiguous)
           infrared/   : 000000.jpg ...
           visible.txt / infrared.txt   (x,y,w,h per line)

NTFS hard links are used where possible so no extra disk copy is needed.
"""
import os
import re
import shutil
import argparse
from pathlib import Path

# Defaults reproduce the environment the paper used; override with CLI args.
SRC = Path(os.environ.get('NOT156_TRAIN_RAW', 'D:/DataMining/2026NOTFusion/NOT156_train_raw/NOT156_train'))
DST = Path(os.environ.get('NOT156_TRAIN_DIR', 'D:/DataMining/2026NOTFusion/NOT156_train_lasher'))
SPEC = Path(os.environ.get('NOT156_TRAIN_SPEC', os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'lib', 'train', 'data_specs', 'not156_train.txt')))


def natural_key(p: Path):
    m = re.search(r'(\d+)', p.name)
    return int(m.group(1)) if m else p.name


def link_or_copy(src: Path, dst: Path):
    try:
        os.link(src, dst)
        return 1, 0
    except (OSError, NotImplementedError):
        shutil.copy2(src, dst)
        return 0, 1


def main():
    global SRC, DST, SPEC
    ap = argparse.ArgumentParser(description='Convert NOT-156 train split to LasHeR layout')
    ap.add_argument('--src', default=str(SRC), help='raw NOT-156 train root (one folder per sequence)')
    ap.add_argument('--dst', default=str(DST), help='output root (LasHeR layout)')
    ap.add_argument('--spec', default=str(SPEC), help='where to write not156_train.txt sequence list')
    args = ap.parse_args()
    SRC, DST, SPEC = Path(args.src), Path(args.dst), Path(args.spec)
    assert SRC.exists(), f'missing {SRC}'
    DST.mkdir(parents=True, exist_ok=True)
    seqs = sorted([p for p in SRC.iterdir() if p.is_dir()])
    print(f'found {len(seqs)} sequences')

    n_link = n_copy = n_seq = 0
    spec_lines = []
    for seq in seqs:
        vis_dir = seq / 'channel'
        tir_dir = seq / 'channel2'
        gt_file = seq / 'groundtruth_rect.txt'
        if not (vis_dir.exists() and tir_dir.exists() and gt_file.exists()):
            print(f'[SKIP] {seq.name}: incomplete')
            continue

        vis_files = sorted([f for f in vis_dir.iterdir() if f.suffix.lower() in ('.jpg', '.png')], key=natural_key)
        tir_files = sorted([f for f in tir_dir.iterdir() if f.suffix.lower() in ('.jpg', '.png')], key=natural_key)
        n = min(len(vis_files), len(tir_files))
        if n == 0:
            print(f'[SKIP] {seq.name}: no frames')
            continue

        out = DST / seq.name
        (out / 'visible').mkdir(parents=True, exist_ok=True)
        (out / 'infrared').mkdir(parents=True, exist_ok=True)

        for i in range(n):
            for src, sub in ((vis_files[i], 'visible'), (tir_files[i], 'infrared')):
                dst = out / sub / f'{i:06d}.jpg'
                if dst.exists():
                    continue
                a, b = link_or_copy(src, dst)
                n_link += a
                n_copy += b

        # ground truth: copy verbatim (already x,y,w,h)
        gt_dst = out / 'visible.txt'
        if not gt_dst.exists():
            shutil.copy2(gt_file, gt_dst)
        gt_ir = out / 'infrared.txt'
        if not gt_ir.exists():
            shutil.copy2(gt_file, gt_ir)

        spec_lines.append(seq.name)
        n_seq += 1
        if n_seq % 20 == 0:
            print(f'  converted {n_seq}/{len(seqs)} sequences')

    SPEC.parent.mkdir(parents=True, exist_ok=True)
    SPEC.write_text('\n'.join(spec_lines) + '\n', encoding='utf-8')
    print(f'DONE: {n_seq} sequences | links={n_link} copies={n_copy}')
    print(f'spec -> {SPEC} ({len(spec_lines)} lines)')


if __name__ == '__main__':
    main()
