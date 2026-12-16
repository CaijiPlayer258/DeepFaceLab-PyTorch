# -*- coding: utf-8 -*-
"""为 PIA 的 SimSwap 配方预训练生成「同身份分组」。

SimSwap 的训练集是 VGGFace2 那种一人一目录：每个 step 抽同一个人物的两张图
（一张当几何输入、一张当 ArcFace latent 来源）。我们的 pretrain_pak 是扁平的
faceset.pak（20872 张，person_name 全是 None），所以先在这里用 ArcFace 归一化
embedding 做贪心聚类（余弦阈值）分出人物组，写成 <pak>_identities.json：

    {"n": 20872, "thr": 0.45, "groups": [[i, j, ...], ...]}   # 只保留 >=2 张的组
同目录还会存 <pak>_identities.json.npy（全部 embedding，方便重聚不同阈值）。

用法：python app/tools/pia_identities.py <pretrain_pak 目录> [阈值=0.45] [权重=重写]
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app" / "engine"))

from samplelib.PackedFaceset import PackedFaceset          # noqa: E402
from models.Model_PIA.pia_net import ArcFaceTorch          # noqa: E402


def compute_embeddings(samples, arc, batch=64):
    embs = []
    t0 = time.time()
    n = len(samples)
    for i in range(0, n, batch):
        imgs = []
        for s in samples[i:i + batch]:
            raw = s.read_raw_file()
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                img = np.zeros((224, 224, 3), np.uint8)
            img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_LINEAR)
            imgs.append((img.astype(np.float32) / 255.0).transpose(2, 0, 1))
        x = torch.from_numpy(np.stack(imgs)).float().cuda()
        with torch.no_grad():
            e = arc.embed(x).cpu().numpy()
        embs.append(e)
        if i % (batch * 25) == 0:
            print("  embed %5d/%d  %.1fs" % (i, n, time.time() - t0), flush=True)
    return np.concatenate(embs, 0).astype(np.float32)


def greedy_cluster(E, thr):
    """余弦相似度贪心聚类：和某个簇心的相似度 >= thr 就并入，否则新建一个簇。"""
    n = E.shape[0]
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
    cent = np.zeros((0, E.shape[1]), np.float32)
    sizes = []
    assign = np.full(n, -1, np.int32)
    for i in range(n):
        if cent.shape[0]:
            sims = cent @ E[i]
            j = int(np.argmax(sims))
            if sims[j] >= thr:
                assign[i] = j
                c = cent[j] * sizes[j] + E[i]
                cent[j] = c / (np.linalg.norm(c) + 1e-8)
                sizes[j] += 1
                continue
        cent = np.vstack([cent, E[i][None]])
        sizes.append(1)
        assign[i] = len(sizes) - 1
    groups = {}
    for i, a in enumerate(assign):
        groups.setdefault(int(a), []).append(i)
    return list(groups.values()), sizes


def main():
    pak = Path(sys.argv[1])
    thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.45
    NN_THR = 0.6
    out = pak.parent / (pak.name + "_identities.json")
    npy = Path(str(out) + ".npy")

    samples = PackedFaceset.load(pak)
    print("samples:", len(samples))
    arc = ArcFaceTorch(str(ROOT / "weights" / "arcface_mbf.onnx")).to("cuda")
    if npy.is_file():
        E = np.load(str(npy))
        print("  reuse embeddings", E.shape)
    else:
        E = compute_embeddings(samples, arc)
        np.save(str(npy), E)

    groups, sizes = greedy_cluster(E, thr)
    keep = [g for g in groups if len(g) >= 2]
    cover = sum(len(g) for g in keep)
    import collections
    hist = collections.Counter(len(g) for g in keep)
    print("thr=%.2f  clusters=%d  (>=2: %d, 覆盖 %d/%d = %.1f%%)"
          % (thr, len(groups), len(keep), cover, len(samples), 100.0 * cover / len(samples)))
    print("  size hist(top10):", sorted(hist.items())[:10], "... max", max(hist) if hist else 0)
    payload = {"n": len(samples), "thr": thr, "groups": keep}
    out.write_text(json.dumps(payload), encoding="utf-8")
    print("  saved:", out)

    # 同身份近邻表（SimSwap 配对用）：每张图 top-K 个余弦 >= NN_THR 的近邻
    build_neighbors(E, pak, k=16, thr=NN_THR)


def build_neighbors(E, pak, k=16, thr=0.6):
    import numpy as np
    E = E.astype(np.float32)
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
    n = E.shape[0]
    nb = np.full((n, k), -1, np.int32)
    sim = np.zeros((n, k), np.float32)
    ch = 512
    for s in range(0, n, ch):
        blk = E[s:s + ch] @ E.T
        b = blk.shape[0]
        blk[np.arange(b), np.arange(s, s + b)] = -1.0
        order = np.argpartition(-blk, k, axis=1)[:, :k]
        for r in range(b):
            cols = order[r]
            v = blk[r, cols]
            m = v >= thr
            cols, v = cols[m], v[m]
            o = np.argsort(-v)
            nb[s + r, :len(o)] = cols[o]
            sim[s + r, :len(o)] = v[o]
    npz = pak.parent / (pak.name + "_nn.npz")
    np.savez_compressed(npz, neighbors=nb, sims=sim, thr=thr)
    have = int((nb[:, 0] >= 0).sum())
    print("  nn saved: %s  (%d/%d 有近邻, 平均 %.1f)" % (npz, have, n, (nb >= 0).sum(1).mean()))


if __name__ == "__main__":
    main()
