# -*- coding: utf-8 -*-
"""PIA —— SimSwap 结构：Encoder → ID Injection Module（AdaIN 残差块）→ Decoder。

对照 SimSwap（Chen et al., CVPRW 2021）：
  · 身份注入模块夹在 Encoder 和 Decoder 之间；
  · 注入块是残差块，BN 换成 AdaIN —— 由身份向量 v 线性生成 gamma/beta，
    对特征做逐通道的缩放 / 平移；
  · 与 SimSwap 的不同：SimSwap 的 v 是 ArcFace 从 source 图里现算的；
    这里 v 是模型内的**可学习参数**（IDVector），推理只喂 DST 一张图。

对外：
  IDBlock(ch, id_dim)              单个 AdaIN 残差块（SimSwap 的 ID-Block）
  IDInjection(ch, id_dim, n)       n 个 IDBlock 堆叠（ID Injection Module）
  IDVector(dim)                    可学习身份向量（nn.ModelBase，可存读权重）
  ArcFaceTorch                     冻结的 ArcFace（onnx→torch），只用于身份损失
"""
from __future__ import annotations

import torch
import torch.nn as torch_nn
import torch.nn.functional as F
from contextlib import nullcontext

from core.leras.nn import nn


class IDBlock(nn.ModelBase):
    """SimSwap 的 ID-Block：残差块，BN 换成 AdaIN(v)。"""

    def __init__(self, ch, id_dim, **kwargs):
        self.ch = int(ch)
        self.id_dim = int(id_dim)
        super().__init__(**kwargs)

    def on_build(self):
        self.conv1 = nn.Conv2D(self.ch, self.ch, kernel_size=3, padding='SAME')
        self.adain1 = nn.AdaIN(self.ch, self.id_dim)
        self.conv2 = nn.Conv2D(self.ch, self.ch, kernel_size=3, padding='SAME')
        self.adain2 = nn.AdaIN(self.ch, self.id_dim)

    def forward(self, x, v):
        # 注入块统一在 fp32 跑：AdaIN 的 gamma/beta 是 matmul，半精度下不稳；
        # 出口按原 dtype 还回去（bf16 autocast 下不改变外部 dtype）。
        x32 = x.float()
        v32 = v.float()
        h = self.conv1(x32)
        h = self.adain1((h, v32))
        h = F.leaky_relu(h, 0.1)
        h = self.conv2(h)
        h = self.adain2((h, v32))
        return (x32 + h).to(x.dtype)


class IDInjection(nn.ModelBase):
    """身份注入模块（SimSwap 的 ID Injection Module）：n 个 IDBlock 串起来。"""

    def __init__(self, ch, id_dim, n_blocks=4, **kwargs):
        self.ch = int(ch)
        self.id_dim = int(id_dim)
        self.n_blocks = int(n_blocks)
        super().__init__(**kwargs)

    def on_build(self):
        self.blocks = [IDBlock(self.ch, self.id_dim) for _ in range(self.n_blocks)]

    def forward(self, x, v):
        for b in self.blocks:
            x = b(x, v)
        return x


class _ParamVec(nn.LayerBase):
    """单个可训练向量层（LayerBase 的 get_weights 负责存读）。"""

    def __init__(self, dim, name=None, **kwargs):
        self.dim = int(dim)
        super().__init__(name=name, **kwargs)

    def build_weights(self):
        dev = getattr(nn, 'device', None)
        self.v = torch_nn.Parameter(torch.zeros(self.dim, device=dev))
        torch_nn.init.normal_(self.v, mean=0.0, std=0.01)

    def forward(self):
        return self.v.view(1, -1)


class IDVector(nn.ModelBase):
    """可学习的身份向量（SimSwap 的 v_S 改成模型内的参数）。"""

    def __init__(self, dim=512, **kwargs):
        self.dim = int(dim)
        super().__init__(**kwargs)

    def on_build(self):
        self.vec = _ParamVec(self.dim)

    def forward(self):
        return self.vec()


class ArcFaceTorch:
    """冻结的 ArcFace（arcface_mbf.onnx → torch），只用于身份损失。

    输入：NCHW、BGR、0..1（DFL 的 target / pred 就是这个格式）。
    预处理与 FacesetProcessor.Filter.ArcFaceONNXExtractor 一致：
      BGR→RGB → resize 112 → (x/255−0.5)/0.5 → CHW
    输出：L2 归一化的 512 维 embedding。
    """

    def __init__(self, onnx_path):
        import onnx
        from onnx2torch import convert
        # 注意：convert(path) 会在 onnx 同目录写临时文件（weights 目录可能只读），
        # 走 convert(onnx.load(path)) 则完全在内存里完成。
        net = convert(onnx.load(str(onnx_path)))
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        self.net = net

    def to(self, device):
        self.net = self.net.to(device)
        return self

    def embed(self, img):
        x = img.float()
        x = x[:, [2, 1, 0], :, :]                       # BGR → RGB
        x = F.interpolate(x, size=(112, 112), mode='bilinear', align_corners=False)
        x = (x - 0.5) / 0.5
        ctx = torch.cuda.amp.autocast(enabled=False) if x.is_cuda else nullcontext()
        with ctx:
            e = self.net(x)
        return F.normalize(e, dim=1)
