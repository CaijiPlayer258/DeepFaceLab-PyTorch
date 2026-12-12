# -*- coding: utf-8 -*-
"""固定判别器：权重永不更新，只当作「感知损失的度量」。

约定路径：<项目根>/weights/GAN/
    GAN.pth            判别器权重（Torch 格式，已按 wscale 反缩放）
    GAN.pth.names.json 张量名表（Saveable 写的）
    meta.json          重建模型需要的参数：patch_size / dims / in_ch

为什么必须带 meta.json：.pth 里只有权重形状。L=5 对应 patch_size 34~64 一大片，
strides 不同前向的空间尺寸就不同（patch=40 是 [2,2,1,2,2]，patch=64 是 [2,2,2,2,2]），
权重形状一样但前向结果差很远。实测同一份权重 gain 从 21.4 掉到 6.6。

## 为什么要有这个东西

普通 GAN 里 D 会跟着 G 一起变，所以 G 被逼着覆盖整个分布。一旦把 D 冻结，
G 的目标就退化成「找一个 D 认为最真的点」—— 因为 D 是常数，最优解与输入无关，
G 会坍缩成常数函数。所以**不能只用 logit**。

正确的用法是特征匹配（LPIPS 那套）：D 冻结，取它中间层的特征图，算 L2。
特征图逐位置保留空间结构，target 不同最优解就不同，不会坍缩。

两条路都提供了，参数分开控制：
    固定判别器特征匹配  -> 安全，推荐
    固定判别器 logit 对抗 -> 会坍缩，只在很小权重时当纹理增强用
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

import torch


def _weights_dir() -> Path:
    """<项目根>/weights/GAN。本文件在 app/engine/core/ 下，往上三层就是根。"""
    return Path(__file__).resolve().parents[3] / 'weights' / 'GAN'


def find_fixed_discriminator(path: Optional[str] = None) -> Optional[Path]:
    """返回可用的 GAN.pth，没有就返回 None（不报错，让调用方静默跳过）。"""
    d = Path(path) if path else _weights_dir()
    p = d / 'GAN.pth'
    return p if p.is_file() else None


def load_fixed_discriminator(path: Optional[str] = None, device: str = 'cuda',
                              dtype=torch.float32):
    """加载固定判别器。返回 (D, meta)，拿不到就 (None, None)。

    D 会被设成 eval() + 所有参数 requires_grad=False。
    调用方拿到后**绝不要**把它塞进任何优化器。
    """
    pth = find_fixed_discriminator(path)
    if pth is None:
        return None, None

    meta_path = pth.parent / 'meta.json'
    meta = {}
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
        except Exception:                                  # noqa: BLE001
            meta = {}

    patch_size = int(meta.get('patch_size', 0) or 0)
    dims = int(meta.get('dims', 0) or 0)
    if patch_size <= 0 or dims <= 0:
        return None, None

    try:
        from core.leras import nn
        from core.leras.models.PatchDiscriminator import UNetPatchDiscriminator
    except Exception:                                      # noqa: BLE001
        return None, None

    try:
        D = UNetPatchDiscriminator(patch_size=patch_size, in_ch=int(meta.get('in_ch', 3) or 3),
                                   base_ch=dims, name='fixed_D')
        D.build()
        D.load_weights(str(pth))
        D = D.to(device=device, dtype=dtype)
        D.eval()
        for _p in D.get_weights():
            _p.requires_grad_(False)
        return D, meta
    except Exception:                                      # noqa: BLE001
        return None, None


def feature_loss(D, pred: torch.Tensor, target: torch.Tensor,
                 levels='auto', per_level_weight: Optional[List[float]] = None) -> torch.Tensor:
    """固定判别器的特征匹配损失（LPIPS 式）。

    D 冻结：target 那一路在 no_grad 里跑，pred 那一路建图让梯度回到 decoder。
    返回标量（已按层平均）。D 为 None 或两边都空时返回 0。

    注意：pred / target 必须是 [B,3,H,W]、值域 0~1 —— 和判别器训练时一致。
    """
    if D is None:
        return torch.zeros((), device=pred.device, dtype=torch.float32)

    with torch.no_grad():
        f_t = D.features(target.detach(), levels=levels)
    f_p = D.features(pred, levels=levels)

    if not f_t or not f_p or len(f_t) != len(f_p):
        return torch.zeros((), device=pred.device, dtype=torch.float32)

    total = torch.zeros((), device=pred.device, dtype=torch.float32)
    for i, (a, b) in enumerate(zip(f_p, f_t)):
        # 两边都 float32 比，fp16 autocast 下特征可能是半精度
        v = (a.float() - b.float()).pow(2).mean()
        if per_level_weight is not None and i < len(per_level_weight):
            v = v * float(per_level_weight[i])
        total = total + v
    return total / float(len(f_p))


def logit_bce(D, pred: torch.Tensor) -> torch.Tensor:
    """固定判别器把 pred 判成「真」的 BCE。

    ★ 单独用会坍缩：D 冻结后最优 G 是「不管输入都输出 D 最认可的那张图」。
    只建议在已有的重建 loss 之上、用很小的权重当纹理增强。
    返回两个分支（center_out / out_conv）BCE 之和，和训练时的 G_gan 同构。
    """
    if D is None:
        return torch.zeros((), device=pred.device, dtype=torch.float32)
    d1, d2 = D(pred)
    ones1 = torch.ones_like(d1)
    ones2 = torch.ones_like(d2)
    import torch.nn.functional as F
    return (F.binary_cross_entropy_with_logits(d1, ones1)
            + F.binary_cross_entropy_with_logits(d2, ones2))
