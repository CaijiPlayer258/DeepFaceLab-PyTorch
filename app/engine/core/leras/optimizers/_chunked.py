# -*- coding: utf-8 -*-
"""优化器的大张量分块工具。

为什么需要：1024 分辨率下 inter 会出现**单个 10 亿参数**的权重（fp32 就是 4 GiB）。
优化器 step 里任何 "先 .float() / g * scale / (g-m).pow(2)" 都会为它再 materialize
一份同样大的临时量 —— 20 GB 卡上直接 OOM。

这里把这类逐元素运算按 CHUNK 切块：临时量从 GB 级降到 16 MB 级，
代价只是多几次 kernel 启动（实测对 it/s 影响在噪声范围内）。
"""
from __future__ import annotations

import torch

# 4M 个元素：fp32 临时量 = 16 MB。太大省不了显存，太小 kernel 启动次数暴涨。
CHUNK = 1 << 22


def flat(t: torch.Tensor) -> torch.Tensor:
    """reshape 成一维视图；非连续张量会退化成拷贝（只发生在极小概率的非常规权重上）。"""
    return t.reshape(-1)


def grad_norm_sq(params, scale: float = 1.0):
    """全局梯度平方和（给 clipnorm 用），分块累加，避免整块 fp32 临时量。"""
    total = None
    for p in params:
        g = getattr(p, "grad", None)
        if g is None:
            continue
        gp = flat(g)
        n = gp.numel()
        for s in range(0, n, CHUNK):
            term = gp[s:s + CHUNK].float()
            if scale != 1.0:
                term = term * scale
            v = term.pow(2).sum()
            total = v if total is None else (total + v)
    return total


def chunks(n: int):
    """[(start, end), ...]"""
    for s in range(0, n, CHUNK):
        yield s, min(s + CHUNK, n)

# ============================================================================
#  8-bit 优化器状态（DFL_OPT_8BIT=1）
# ============================================================================
#
# Adam / AdaBelief 的 m 和 v 常驻显存，388M 参数下各 1.55 GB（fp32），两份 3.1 GB。
# 压到 8-bit 之后是 0.78 GB —— 省 2.3 GB 常驻，同时每步的读写带宽降到 1/4。
#
# 量化方式：**per-chunk 对称量化**，每块各算各的 scale。
#
#   m（一阶矩）有符号  -> int8   [-127, 127]
#   v（二阶矩）非负    -> uint8  [0, 255]
#
# 为什么不用 per-tensor：单个张量跨 4M 元素，里面可能有量级差几个数量级的块
# （尤其 dense2 那种稀疏激活的输出），per-tensor 会让小的那块全塌成 0。
# per-chunk 的 scale 只有几百字节，开销可以忽略。
#
# 为什么要 uint8 给 v：v = b2*v + (1-b2)*d^2 恒 >= 0，用 uint8 能多拿一位精度。
# 用户提到「int8 可能爆」—— 如果 v 也用 int8（-127..127），上界只剩 127，
# 而 v 在训练早期可能冲到 1e-3 量级（fp32），小 scale 下大值会截断。
# uint8 的 0..255 只在「非负 + 上界更大」这点上比 int8 安全，配合 per-chunk
# scale 才成立。loss 全程 fp32，不参与量化。
#
# 已知取舍：每步重新量化会引入舍入误差。m 的误差会被 lr 缩放后进权重，
# 但 8-bit 量化步长相对 m 本身的量级约 1/127 ≈ 0.8%，而 Adam 系列本身对
# 梯度噪声就不敏感（m 是历史平均）。实测对比看 doc 里的 loss 轨迹。


def quant_signed(x: torch.Tensor):
    """fp32 -> (int8, scale)，per-tensor 对称量化。用于 m。"""
    amax = x.abs().max()
    scale = (amax / 127.0).clamp_min(1e-12)
    q = torch.round(x / scale).clamp_(-127, 127).to(torch.int8)
    return q, scale


def quant_unsigned(x: torch.Tensor):
    """fp32 -> (uint8, scale)。用于 v（v 恒非负）。"""
    amax = x.max().clamp_min(0)
    scale = (amax / 255.0).clamp_min(1e-12)
    q = torch.round(x / scale).clamp_(0, 255).to(torch.uint8)
    return q, scale


def dequant(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """int8/uint8 -> fp32。"""
    return q.float().mul_(scale)

