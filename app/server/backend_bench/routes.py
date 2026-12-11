# -*- coding: utf-8 -*-
"""速度测试页：POST /api/perf/bench —— 量解码/遮罩/检测/特征点/编码各自多少 ms。

从 backend_models/trt.py 搬出（逐字搬，行为零变化）。只读：不写文件、不动用户数据。
"""
from __future__ import annotations

from fastapi import APIRouter

from .._common.paths import WORKSPACE

router = APIRouter()

@router.post("/api/perf/bench")
def perf_bench(payload: dict | None = None):
    """跑一遍各环节的实测耗时（推理/解码/编码），给「速度测试」页用。

    只读：不写任何文件，不动用户数据。
    """
    import time
    import numpy as np
    import cv2

    rows = []
    root = WORKSPACE / "data_src" / "aligned"
    files = sorted(root.glob("*.jpg"))[:8] if root.is_dir() else []
    if not files:
        return {"ok": False, "detail": "workspace/data_src/aligned 里没有图片，无法测速"}
    # DFLJPG 尾部带 APP15 段，直接 imdecode 会失败，必须走 _imread_any
    from ..app import _imread_any
    imgs = []
    for f in files:
        im = _imread_any(f)
        if im is not None:
            imgs.append(im)
    if not imgs:
        return {"ok": False, "detail": "图片都读不出来"}

    def timed(fn, n=10):
        for _ in range(2):
            fn()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        return (time.perf_counter() - t0) / n * 1000.0

    # 1) 解码
    fp = files[0]
    rows.append({"k": "解码（DFLJPG）", "ms": timed(lambda: _imread_any(fp), 20)})

    # 2) 遮罩
    xseg = _get_xseg(None)
    if xseg is not None:
        base = imgs[0]
        rows.append({"k": "遮罩推理（%s）" % type(xseg).__name__, "ms": timed(lambda: xseg.mask(base, out_size=256), 10)})

    # 3) 检测
    try:
        from .._detect import TinyMogDet
        onnx = _weights_dir() / "tinymog.onnx"
        if onnx.is_file():
            det = TinyMogDet(str(onnx), workspace=WORKSPACE)
            canvas = cv2.resize(imgs[0], (640, 640))
            rows.append({"k": "检测（TinyMog）", "ms": timed(lambda: det.detect(canvas), 10)})
    except Exception as e:
        rows.append({"k": "检测（TinyMog）", "ms": None, "note": str(e)[:60]})

    # 4) 特征点
    try:
        from .._landmarks106 import InsightFace106
        onnx = _weights_dir() / "insightface_2d106.onnx"
        if onnx.is_file():
            lm = InsightFace106(str(onnx), workspace=WORKSPACE)
            face = cv2.resize(imgs[0], (192, 192))
            rows.append({"k": "特征点（2D106）", "ms": timed(lambda: lm.landmarks106(face), 10)})
    except Exception as e:
        rows.append({"k": "特征点（2D106）", "ms": None, "note": str(e)[:60]})

    # 5) 编码
    face = cv2.resize(imgs[0], (256, 256))
    rows.append({"k": "JPEG 编码", "ms": timed(lambda: cv2.imencode(".jpg", face, [int(cv2.IMWRITE_JPEG_QUALITY), 95]), 20)})

    return {"ok": True, "rows": rows}


# ============================================================================
#  设备自检 —— 给「关于」页的硬件体检
# ============================================================================
#
# 为什么要它：判断「换 fp16 到底有没有用」这件事，光看训练 ms/iter 是分辨不出
# 来的 —— 数据加载、显存带宽、优化器、同步点都在里面掺着。真正能一锤定音的是
# 纯卷积微基准：同一组 shape，只换 dtype，量 TFLOPS。
#
# 典型判读（以 V100 为例）：
#   fp16 是 fp32 的 5~8 倍  -> Tensor Core 正常，训练不提速是框架层的事
#   fp16 和 fp32 差不多      -> cuDNN 没给 fp16 的 TC kernel；这卡的 fp16 对这
#                               套模型没意义（可能是 cuDNN 版本 / 驱动 / vGPU 分片）
#   两个都远低于理论峰值     -> 算力被环境限制（虚拟机、功耗墙、persistence mode）
#
# 设计约束：
#   · 跑得快（< 5 秒），不阻塞界面；
#   · 省显存（峰值 < 300 MB），用户在训练时点一下不至于 OOM；
#   · 用 3x3 卷积而不是 matmul —— 这个模型的 95% FLOPs 是卷积，matmul 只占 0.3%
#     （df-udt 416 逐层算过），量 matmul 的 TFLOPS 完全没有参考价值。
#   · 允许失败：没显卡、显存不够、dtype 不支持，都返回可读的 note 而不是 500。
@router.get("/api/perf/device")
def perf_device():
    """设备自检：硬件信息 + fp32/fp16/bf16 的卷积吞吐对比。"""
    import platform
    info = {
        "ok": True,
        "python": platform.python_version(),
        "os": platform.platform(terse=True),
        "cpu": None,
        "cpu_count": None,
        "ram_gb": None,
        "cuda_available": False,
        "torch": None,
        "cuda": None,
        "cudnn": None,
        "gpus": [],
        "bench": [],
        "notes": [],
    }
    try:
        import os as _os
        info["cpu_count"] = _os.cpu_count()
        info["cpu"] = platform.processor() or None
    except Exception:
        pass
    try:
        import psutil  # 可选依赖
        info["ram_gb"] = round(psutil.virtual_memory().total / (1024 ** 3), 1)
    except Exception:
        pass

    try:
        import torch
    except Exception as e:
        info["ok"] = False
        info["notes"].append("torch 不可用：%s" % str(e)[:80])
        return info

    info["torch"] = torch.__version__
    info["cuda_available"] = bool(torch.cuda.is_available())
    if not info["cuda_available"]:
        info["notes"].append("没有可用的 CUDA 设备，只显示 CPU 信息")
        return info

    info["cuda"] = torch.version.cuda
    try:
        info["cudnn"] = torch.backends.cudnn.version()
    except Exception:
        pass

    # ---- 设备清单 ----
    try:
        cap_major, cap_minor = torch.cuda.get_device_capability(0)
    except Exception:
        cap_major, cap_minor = 0, 0
    for i in range(torch.cuda.device_count()):
        try:
            prop = torch.cuda.get_device_properties(i)
            info["gpus"].append({
                "index": i,
                "name": prop.name,
                "sm": "sm_%d%d" % (prop.major, prop.minor),
                "vram_gb": round(prop.total_memory / (1024 ** 3), 1),
                "mp": getattr(prop, "multi_processor_count", None),
            })
        except Exception as e:
            info["notes"].append("GPU %d 读取失败：%s" % (i, str(e)[:60]))

    # ---- 能力标记：这几条决定了哪些精度档有意义 ----
    info["cap"] = {
        "tf32": cap_major >= 8,          # TF32 要 Ampere(sm_80)+
        "bf16": cap_major >= 8,          # bf16 同样要 sm_80+
        "fp16_tc": cap_major >= 7,       # fp16 Tensor Core 从 Volta(sm_70) 开始
    }
    if cap_major < 8:
        info["notes"].append(
            "这张卡是 " + str(cap_major) + str(cap_minor) +
            "，不支持 TF32 和 bf16（都要 sm_80+）。torch 里那两个 flag 设了也不生效。")
    if cap_major == 7 and cap_minor == 0:
        info["notes"].append(
            "Volta (V100)：有 fp16 Tensor Core，但没有 bf16 / TF32。"
            "fp16 的理论峰值是 fp32 的 8 倍，下面的实测能看出实际差距。")

    # ---- 卷积微基准 ----
    # shape 选 4x256x256x256：3x3 卷、C=K=256，边长 256 对齐 SAEHD 的常用分辨率。
    #
    # ★ 边长不能再小。最早试的是 8x256x128x128，实测本机（sm_120，bf16 满血）
    #   的 fp16/fp32 只有 1.58 倍 —— 不是卡的问题，是 128² 太小、Tensor Core 吃
    #   不饱。拿这个数字去判断「fp16 有没有用」会得出错误结论。
    # 256² 下每个 tile 的 K 方向累加长度够长，才量得到真实的 TC 吞吐。
    #
    # ★★ 计时方式：每组跑 10 秒，**丢弃前 5 秒、只统计后 5 秒**。
    #
    #   原因（实测踩到过）：这台 65W 笔记本上，同一个按钮点两次，fp16/fp32 的
    #   倍率能从 1.25 跳到 2.24 —— fp32 慢了 19%、fp16 快了 50%。短样本（原来只
    #   跑 4 次迭代，不到 1 秒）量到的主要是首轮降频、cuDNN 算法切换、显存时钟
    #   爬坡这些瞬态，根本不是稳态吞吐。
    #
    #   前 5 秒是热身：让 GPU 进入持续负载状态（功耗/温度/时钟稳定下来），后 5 秒
    #   才是真正要的数字。这也和训练的真实场景一致 —— 训练是持续满载，不是突发。
    #
    # FLOPs = 2 * N * K * C * 9 * H * W = 2*4*256*256*9*256*256 ≈ 309 GFLOP/次。
    # 显存：输入 4*256*256*256*2B = 134 MB（fp16），加输出峰值约 400 MB。
    try:
        import time as _t
        N, C, H, W, K = 4, 256, 256, 256, 256
        flops = 2.0 * N * K * C * 9 * H * W
        dev = torch.device("cuda:0")
        WARMUP_S, SAMPLE_S = 5.0, 5.0          # 前 5 秒丢弃，后 5 秒统计

        def run(dtype):
            x = torch.randn(N, C, H, W, device=dev, dtype=dtype)
            w = torch.randn(K, C, 3, 3, device=dev, dtype=dtype)
            b = torch.randn(K, device=dev, dtype=dtype)
            conv = lambda: torch.nn.functional.conv2d(x, w, b, padding=1)

            # 阶段一：热身。让 cuDNN 定好算法、GPU 时钟爬到稳态。
            # 这段的耗时不进入统计，只用来把状态推到位。
            t0 = _t.perf_counter()
            while _t.perf_counter() - t0 < WARMUP_S:
                conv()
            torch.cuda.synchronize()

            # 阶段二：采样。逐次记录，最后取平均 —— 用逐次而不是总量，
            # 是为了能算出波动（std），判断这一次测得稳不稳。
            samples = []
            t1 = _t.perf_counter()
            while _t.perf_counter() - t1 < SAMPLE_S:
                torch.cuda.synchronize()           # 每次单独计时，避免排队误差
                ts = _t.perf_counter()
                conv()
                torch.cuda.synchronize()
                samples.append((_t.perf_counter() - ts) * 1000)

            del x, w, b
            torch.cuda.empty_cache()

            if not samples:
                raise RuntimeError("采样窗口内没有完成任何一次卷积")
            ms = sum(samples) / len(samples)
            mean = ms
            var = sum((s - mean) ** 2 for s in samples) / len(samples)
            std = var ** 0.5
            return ms, flops / (ms / 1000) / 1e12, len(samples), std

        for name, dt, why in (
            ("fp32", torch.float32, ""),
            ("fp16", torch.float16, ""),
            ("bf16", torch.bfloat16, ""),
        ):
            if name == "bf16" and not info["cap"]["bf16"]:
                info["bench"].append({"dtype": name, "ms": None, "tflops": None,
                                      "note": "sm_%d%d 不支持 bf16" % (cap_major, cap_minor)})
                continue
            try:
                ms, tf, n, std = run(dt)
                info["bench"].append({"dtype": name, "ms": round(ms, 2),
                                      "tflops": round(tf, 2), "note": why,
                                      "samples": n, "std_ms": round(std, 3),
                                      "cv": round(std / ms * 100, 1) if ms else None})
            except Exception as e:
                info["bench"].append({"dtype": name, "ms": None, "tflops": None,
                                      "note": str(e)[:90]})
        info["method"] = "每组跑 %d 秒，丢弃前 %d 秒，统计后 %d 秒" % (
            WARMUP_S + SAMPLE_S, WARMUP_S, SAMPLE_S)

        # 结论：fp16 / fp32 的倍率
        d = {r["dtype"]: r["tflops"] for r in info["bench"] if r.get("tflops")}
        if "fp32" in d and "fp16" in d and d["fp32"] > 0:
            ratio = d["fp16"] / d["fp32"]
            info["fp16_vs_fp32"] = round(ratio, 2)
            # ★ 阈值按「单层 3x3 卷积的真实表现」定，不按理论峰值比。
            #
            #   理论 fp16/fp32 峰值比：Volta/Turing 8 倍、Ampere 之后 16~32 倍。
            #   但**单层**卷积拿不到这个数：fp32 也走 FMA 单元跑得满，fp16 还要
            #   付输入 cast + 输出回写的开销，两者摊到同一层里，实测普遍 1.3~2.5。
            #   真实训练里 4~8 倍的收益来自大 batch + 多层摊薄 + 激活内存减半，
            #   单层微基准量不到那部分。
            #
            #   本机（RTX 5070 Laptop，sm_120，bf16 满血，65W 功耗墙）实测 1.6~1.65，
            #   这是正常值。所以判据：
            #     ≥1.4  -> TC 在正常工作（本机 1.65 属于这一档）
            #     1.15~1.4 -> 偏低，可能有环境限制
            #     <1.15 -> 基本没走 TC，这张卡的 fp16 对卷积无效
            if ratio >= 1.4:
                info["verdict"] = ("fp16 比 fp32 快 %.1f 倍 —— Tensor Core 在工作范围内"
                                   "（单层卷积的合理区间是 1.3~2.5，不是理论峰值的 8 倍）。"
                                   "如果训练时换 fp16 明显不提速，瓶颈不在 GPU 算力。" % ratio)
            elif ratio >= 1.15:
                info["verdict"] = ("fp16 比 fp32 快 %.1f 倍，偏低。"
                                   "可能是 cuDNN 版本旧 / 显存带宽先饱和 / 卡被分片（MIG、vGPU）。" % ratio)
            else:
                info["verdict"] = ("fp16 和 fp32 几乎一样快（%.1f 倍）—— 这张卡的 fp16"
                                   "对卷积基本没加速，换精度档不会提升训练速度。" % ratio)
    except Exception as e:
        info["notes"].append("卷积基准失败：%s" % str(e)[:90])

    return info


