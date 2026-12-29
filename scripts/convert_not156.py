"""
将 NOT-156 的 OTB 格式转换为 SEATrack 评测脚本期望的 LasHeR/RGBT234 格式。

原始结构（每个序列）:
    seq/channel/   000001ll.jpg ...   (微光可见光)
    seq/channel2/  000001t.jpg  ...   (热红外)
    seq/groundtruth_rect.txt         (x,y,w,h, 逗号分隔)

目标结构:
    seq/visible/   -> 硬链接/复制自 channel
    seq/infrared/  -> 硬链接/复制自 channel2
    seq/visible.txt, seq/infrared.txt

图像用 NTFS 硬链接（os.link），几乎不占额外空间且瞬间完成；
若硬链接不可用则自动退回复制。

用法:
    python convert_not156.py --zip NOT156_test.zip --out NOT156_test_lasher
"""

import argparse
import os
import shutil
import zipfile
from pathlib import Path


def link_or_copy_tree(src: Path, dst: Path):
    """优先硬链接，失败则复制。"""
    dst.mkdir(parents=True, exist_ok=True)
    n_link = n_copy = 0
    for f in src.iterdir():
        if not f.is_file():
            continue
        target = dst / f.name
        try:
            os.link(f, target)   # NTFS 硬链接
            n_link += 1
        except (OSError, NotImplementedError):
            shutil.copy2(f, target)
            n_copy += 1
    return n_link, n_copy


def convert(zip_path, out_dir):
    zip_path = Path(zip_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        top = names[0].split('/')[0]
        seqs = sorted({n.split('/')[1] for n in names if len(n.split('/')) >= 2 and n.split('/')[1]})
        print(f'zip: {zip_path.name} | 顶层: {top} | 序列数: {len(seqs)}')

        # 整包解压到 raw 临时目录（一次解压，比逐文件读快得多）
        raw = out_dir.parent / (out_dir.name + '_raw')
        if not (raw / top).exists():
            print(f'解压中 -> {raw} ...')
            z.extractall(raw)
            print('解压完成')
        else:
            print(f'已解压，复用: {raw}')

    raw_root = raw / top
    total_link = total_copy = 0
    for i, seq in enumerate(seqs, 1):
        src = raw_root / seq
        dst = out_dir / seq
        if not src.exists():
            continue
        dst.mkdir(parents=True, exist_ok=True)

        ch, ch2 = src / 'channel', src / 'channel2'
        if ch.exists():
            a, b = link_or_copy_tree(ch, dst / 'visible')
            total_link += a; total_copy += b
        if ch2.exists():
            a, b = link_or_copy_tree(ch2, dst / 'infrared')
            total_link += a; total_copy += b

        gt = src / 'groundtruth_rect.txt'
        if gt.exists():
            data = gt.read_bytes()
            (dst / 'visible.txt').write_bytes(data)
            (dst / 'infrared.txt').write_bytes(data)

        if i % 10 == 0:
            print(f'  已转换 {i}/{len(seqs)}')

    print(f'完成: {len(seqs)} 序列 | 硬链接 {total_link} 个, 复制 {total_copy} 个 -> {out_dir}')
    sample = sorted(out_dir.iterdir())[0]
    nv = len(list((sample / 'visible').glob('*')))
    nt = len(list((sample / 'infrared').glob('*')))
    print(f'校验 {sample.name}: visible={nv}, infrared={nt}, gt={(sample/"visible.txt").exists()}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    convert(args.zip, args.out)
