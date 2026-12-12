# -*- coding: utf-8 -*-
"""数据处理的 HTTP 薄层：/api/state（版本 / 运行时 / 端口 / 数据集 / 模型 / 能力）。

路由函数体原样从 app/server/app.py 搬过来（只把 @app.get 换成 @router.get）。
"""
from __future__ import annotations

import os
from pathlib import Path

import threading

from fastapi import APIRouter, HTTPException

from .._common.jobs import JOB
from .._common.paths import WORKSPACE as _WORKSPACE, _APP_ROOT

from .stats import (_capabilities, _dataset, _models, _ports, _ports_status,
                    _runtime, _version)
from .maskops import _mask_worker

router = APIRouter()


@router.get("/api/state")
def state():
    return {
        "version": _version(),
        "runtime": _runtime(),
        "ports_status": _ports_status(),
        "datasets": {"src": _dataset("data_src"), "dst": _dataset("data_dst")},
        "models": _models(),
        "ports": _ports(),
        "capabilities": _capabilities(),
        # 预览模式（serve.py --preview）：给设计工作台那类独立浏览器会话用，
        # 前端据此跳过协议门、把登录态当已登录，好让画布直接看到真实界面。
        "preview": os.environ.get("DFL_PREVIEW") == "1",
    }


@router.get("/api/dataset/mask/progress")
def dataset_mask_progress():
    """应用遮罩的进度：直接取 JOB.snapshot()（pct/done/total/rate/eta/msg）。"""
    snap = JOB.snapshot()
    return {"running": snap["running"], "pct": int(snap["pct"] or 0),
            "msg": snap["msg"], "done": snap["done"], "total": snap["total"],
            "speed": snap["rate"], "eta": snap["eta"], "stage": snap["stage"]}


@router.post("/api/dataset/mask")
def dataset_mask(payload: dict | None = None):
    """POST {dir: 'data_src/aligned', workers: 8} —— 给整个目录补 XSeg 遮罩。"""
    payload = payload or {}
    # 路径按常规解析：绝对路径原样用，相对路径相对软件根目录（.）；
    # 不做额外的前缀限制，也不做任何自动拼接
    raw_dir = str(payload.get("dir") or "data_src/aligned")
    p = Path(raw_dir)
    if p.is_absolute():
        root = p.resolve()
    else:
        # 相对路径先按工作区解析（数据都放 workspace/ 下），再退回软件根目录。
        # 以前只认 _APP_ROOT，于是 data_src 变成 <仓库根>/data_src —— 永远不存在。
        _ws = (_WORKSPACE / p)
        root = (_ws if _ws.is_dir() else (_APP_ROOT / p)).resolve()
    if not root.is_dir():
        # 这里以前写的是 rel —— 变量根本不存在，于是「目录不存在」变成 NameError，
        # FastAPI 回 500 纯文本 Internal Server Error，前端 r.json() 直接抛
        # Unexpected token 'I'。报错要报得出来，不能自己先崩。
        raise HTTPException(404, "目录不存在：%s" % root)
    workers = int(payload.get("workers") or 8)
    # 遮罩类型：lite / xseg（对应 XSegLite / XSeg 两个模型）；res 是写入 DFLJPG 的遮罩尺寸
    model = str(payload.get("model") or "lite").lower()
    if model not in ("lite", "xseg"):
        raise HTTPException(400, "model 只能是 lite 或 xseg")
    res = int(payload.get("res") or 256)
    if res not in (256, 512):
        raise HTTPException(400, "res 只能是 256 或 512")
    with JOB.lock:
        JOB.running = True
        JOB.msg = "启动应用遮罩…"
    threading.Thread(target=_mask_worker, args=(str(root), workers, model, res), daemon=True).start()
    return {"ok": True, "dir": str(root), "workers": workers, "model": model, "res": res}


@router.post("/api/dataset/angles")
def dataset_angles(payload: dict | None = None):
    """读 aligned 目录里每张 DFLJPG 的 yaw/pitch/roll，给「角度可视化」画图用。

    ★ 这个页面以前是个半成品：前端 `drawAngle()` 画得挺完整（散点图、格子图、
      坐标网格都有），但数据来源是 `anglePoints()` 里 `gauss(0, 22)` 生成的
      **随机假点**，而且页面上没有任何触发计算的按钮 —— 数据集路径框也从来没被读过。
      用户看到的就是一张永远一样、跟自己的数据没关系的图。

      角度本身是现成的：`_align_stream` 对齐时把 pose_from_kps 算出的 yaw/pitch/roll
      写进了 DFLJPG 的 meta（见 align_stream.py:488），这里只是把它读出来。
    """
    from .._vision.align import read_dfljpg_meta, pose_from_kps

    payload = payload or {}
    raw = (payload.get("dir") or "").strip().strip('\'"“”').strip()
    if not raw:
        raw = "workspace/data_src/aligned"
    # 相对路径按工作区解析（前端那个框里填的就是 workspace\\data_src\\ 这种）
    p = Path(raw)
    if not p.is_absolute():
        p = (_APP_ROOT.parent / p) if (_APP_ROOT.parent / p).is_dir() else (Path.cwd() / p)
    if not p.is_dir():
        # 常见的「填了 data_src 但没填 aligned」，自动往下找一层
        cand = p / "aligned"
        if cand.is_dir():
            p = cand
        else:
            raise HTTPException(404, "目录不存在：%s" % p)

    exts = {".jpg", ".jpeg"}
    files = []
    try:
        files = [f for f in p.iterdir() if f.is_file() and f.suffix.lower() in exts]
    except OSError as e:
        raise HTTPException(500, "目录读不了：%s（%s）" % (p, e))

    pts = []
    no_pose = 0
    bad = 0
    for f in files:
        try:
            m = read_dfljpg_meta(f)
        except Exception:
            bad += 1
            continue
        if not m:
            bad += 1
            continue
        y, pi, r = m.get("yaw"), m.get("pitch"), m.get("roll")

        # ★ 老数据里没有这三个字段（它们是最近才在 _align_stream 里写进去的）。
        #   实测 workspace/data_src/aligned 的 4523 张、data_dst/aligned 的 40646 张
        #   全都只有 landmarks / source_landmarks / source_rect —— 直接读 meta 会得到
        #   一片 None，页面上还是空的。
        #
        #   所以缺的时候从 landmarks 现场算一遍：pose_from_kps 要的是**原图**的 5 点
        #   和原图检测框，meta 里的 source_landmarks（68 点）+ source_rect 正好够用。
        #   5 点索引用标准的 [左眼, 右眼, 鼻尖, 左嘴角, 右嘴角] = [36, 45, 30, 48, 54]。
        if y is None or pi is None:
            kps68 = m.get("source_landmarks")
            rect = m.get("source_rect")
            if kps68 is not None and rect is not None:
                try:
                    import numpy as _np
                    a = _np.asarray(kps68, dtype=_np.float64)
                    if a.ndim == 2 and a.shape[0] >= 68:
                        k5 = a[[36, 45, 30, 48, 54]]
                        cy, cp, cr = pose_from_kps(k5, rect)
                        if cy is not None:
                            y, pi, r = cy, cp, cr
                except Exception:
                    pass
        if y is None or pi is None:
            no_pose += 1
            continue
        try:
            pts.append({"y": round(float(y), 2), "p": round(float(pi), 2),
                        "r": round(float(r or 0.0), 2), "n": f.name})
        except (TypeError, ValueError):
            no_pose += 1

    # 四分位统计，前端工具栏上显示，用户一眼能看出这批素材偏不偏
    def _stat(vals):
        if not vals:
            return None
        v = sorted(vals)
        n = len(v)
        def q(k):
            i = min(n - 1, max(0, int(round(k * (n - 1)))))
            return round(v[i], 1)
        return {"min": round(v[0], 1), "p25": q(0.25), "med": q(0.5),
                "p75": q(0.75), "max": round(v[-1], 1)}

    return {"ok": True, "dir": str(p), "files": len(files),
            "with_pose": len(pts), "no_pose": no_pose, "bad": bad,
            "points": pts,
            "yaw": _stat([x["y"] for x in pts]),
            "pitch": _stat([x["p"] for x in pts]),
            "roll": _stat([x["r"] for x in pts])}




# 启动时后台核对一次引擎状态（md5 + SM 对不上会被标成过期/未编译）
