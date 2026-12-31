# -*- coding: utf-8 -*-
"""Build ROI 2x micro-detail pilot dataset from 512 aligned facesets.

Each sample: input64 (degraded 256-scale crop), target64 (sharp 256-scale crop),
target128 (512-scale crop). ROIs: left eye+brow, right eye+brow, mouth.
"""
import argparse, random, sys
from pathlib import Path
import numpy as np
import cv2
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(r'D:\MyProject\DeepFaceLab-PyTorch-4.1')
SRC = ROOT / 'workspace' / 'haixiu7'
DST = ROOT / 'workspace' / 'data_dst' / 'aligned'
OUT = ROOT / 'workspace' / 'experiments' / 'roi_detail' / 'data'
# pixel boxes in 512 aligned face (128x128 each)
ROIS = {
    'eye_l': (92, 120, 220, 248),
    'eye_r': (292, 120, 420, 248),
    'mouth': (192, 284, 320, 412),
}

def load_rgb(path):
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise RuntimeError('read fail ' + str(path))
    if im.shape[0] != 512 or im.shape[1] != 512:
        im = cv2.resize(im, (512, 512), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

def make_samples(paths, split, n_total=12000 if False else 0):
    pass

def build_for_paths(paths, out_prefix):
    n = len(paths) * len(ROIS)
    in64 = np.lib.format.open_memmap(str(out_prefix) + '_in64.npy', mode='w+', dtype=np.uint8, shape=(n,64,64,3))
    tg64 = np.lib.format.open_memmap(str(out_prefix) + '_tg64.npy', mode='w+', dtype=np.uint8, shape=(n,64,64,3))
    tg128 = np.lib.format.open_memmap(str(out_prefix) + '_tg128.npy', mode='w+', dtype=np.uint8, shape=(n,128,128,3))
    names = []
    def work(item):
        idx, p = item
        im = load_rgb(p)
        res = []
        for ri, (rname, (x0,y0,x1,y1)) in enumerate(ROIS.items()):
            t128 = im[y0:y1, x0:x1]
            t64 = cv2.resize(t128, (64,64), interpolation=cv2.INTER_AREA)
            lo = cv2.resize(t64, (32,32), interpolation=cv2.INTER_AREA)
            i64 = cv2.resize(lo, (64,64), interpolation=cv2.INTER_LINEAR)
            res.append((idx*3+ri, i64, t64, t128))
        return res
    with ThreadPoolExecutor(max_workers=4) as ex:
        for k, batch in enumerate(ex.map(work, enumerate(paths))):
            for j, i64, t64, t128 in batch:
                in64[j] = i64; tg64[j] = t64; tg128[j] = t128
            if (k+1) % 250 == 0:
                print('processed', k+1, '/', len(paths), flush=True)
    in64.flush(); tg64.flush(); tg128.flush()
    return n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src-n', type=int, default=2000)
    ap.add_argument('--dst-n', type=int, default=2000)
    ap.add_argument('--val-src', type=int, default=120)
    ap.add_argument('--val-dst', type=int, default=120)
    ap.add_argument('--seed', type=int, default=20261231)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    src_files = sorted(SRC.glob('*.jpg'))
    dst_files = sorted(DST.glob('*.jpg'))
    print('all files', len(src_files), len(dst_files), flush=True)
    rng.shuffle(src_files); rng.shuffle(dst_files)
    val = src_files[:args.val_src] + dst_files[:args.val_dst]
    train = src_files[args.val_src:args.val_src+args.src_n] + dst_files[args.val_dst:args.val_dst+args.dst_n]
    print('train faces', len(train), 'val faces', len(val), flush=True)
    ntr = build_for_paths(train, OUT / 'train')
    nva = build_for_paths(val, OUT / 'val')
    print('done train', ntr, 'val', nva)
    # save manifest
    import json
    (OUT / 'manifest.json').write_text(json.dumps({
        'rois': ROIS, 'train_faces': len(train), 'val_faces': len(val),
        'train_samples': ntr, 'val_samples': nva,
        'input': 'target64 -> 32 area -> 64 bilinear; target128 from 512 aligned crop',
        'seed': args.seed,
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    print('saved', OUT)

if __name__ == '__main__':
    main()
