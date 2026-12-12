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
# **只量化 m（一阶矩），v 保持 fp32。**
#
# 388M 参数下状态从 8B/参数（m4 + v4）降到 5B（m1 + v4），
# 3.10 GB -> 1.94 GB，省 1.16 GB 常驻；m 的每步读写带宽降到 1/4。
#
# ## 为什么 v 不量化（踩过）
#
# 试过把 v 也压到 uint8：中位相对误差 0.4%（正常），但 max|diff| 冲到 6.07，
# 而参数本身量级只有 0.04 —— 个别参数直接跑飞。
# v 的取值跨好几个数量级，同一块里可能同时有 1e-3 和 1e-12，量化步长按 max
# 定，小的那些全塌成 0；而 update = m / (sqrt(v) + eps)，v=0 时分母只剩 eps，
# step 瞬间放大几个量级。这条路封死。
#
# ## 为什么块要小（BLOCK=2048，不是 CHUNK=4M）
#
# 量化块和计算块是两个东西：计算按 CHUNK=4M 切是为了少启动 kernel，
# 但量化必须按 2048 切 —— 块内的量级越接近，scale 越准。
#
# 实测（200k 参数 / 60 步 / 只量化 m / 对比 fp32，参数量级 4.06e-02）：
#
#   量化块       max|diff|     中位相对误差
#   4M          3.04e-03      0.467%
#   2048        3.96e-03      0.355%
#   256         3.33e-03      0.299%
#
# 2048 和 256 差别不大，取 2048（和 bitsandbytes 的 8-bit Adam 一致）。
# max|diff| 约参数自身量级的 10%，中位误差 0.35%。
#
# ## 没有加误差反馈
#
# 试过（把量化残差累加到下一步梯度），中位误差 0.467% -> 0.324%，
# 但残差本身要存一份 fp32（+4B/参数），比省下来的还多 —— 收益为负。放弃了。
#
# loss 全程 fp32，不参与量化。

# 量化块大小。和 CHUNK 无关：CHUNK 管计算分块（少 kernel），BLOCK 管量化精度。
QBLOCK = 2048


def _blocks(x: torch.Tensor, blk: int = QBLOCK):
    """把一维张量按 blk 切成 (nb, blk)，尾部不足的补零。返回 (view, n, nb)。"""
    n = x.numel()
    nb = (n + blk - 1) // blk
    if n % blk:
        x = torch.cat([x, x.new_zeros(nb * blk - n)])
    return x.view(nb, blk), n, nb


def quant_m(x: torch.Tensor):
    """fp32 一维 -> (int8 视图, per-block scale[nb])。对称量化，用于 m。"""
    xb, n, nb = _blocks(x)
    amax = xb.abs().amax(dim=1).clamp_min(1e-12)
    scale = amax / 127.0
    q = torch.round(xb / scale.unsqueeze(1)).clamp_(-127, 127).to(torch.int8)
    return q.view(-1)[:n], scale


def dequant_m(q: torch.Tensor, scale: torch.Tensor, n: int, blk: int = QBLOCK):
    """int8 + per-block scale -> fp32 一维（长度 n）。"""
    nb = (n + blk - 1) // blk
    qb = q.view(nb, blk) if q.numel() == nb * blk else None
    if qb is None:
        pad = torch.zeros(nb * blk - n, dtype=q.dtype, device=q.device)
        qb = torch.cat([q, pad]).view(nb, blk)
    return (qb.float() * scale.unsqueeze(1)).view(-1)[:n]


def n_qblocks(n: int, blk: int = QBLOCK) -> int:
    return (n + blk - 1) // blk

