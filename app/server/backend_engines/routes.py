# -*- coding: utf-8 -*-
"""引擎编译页的后端：GET /api/engines（状态）+ POST /api/engines/build（编译）。

从 backend_models/trt.py 搬出（原第 23-176 行，逐字搬，行为零变化）：
  _engine_job / _engine_job_lock   编译任务状态（前端轮询同一个 job）
  _engine_roots()                  找 onnx 的三个根：工作区 → weights 平铺 → 仓库根
  _engines_verify_all()            启动时后台核一遍（md5 + SM）
  _engine_build_worker(name)       子进程跑 _trt_build.py，解析 @@P/@@OK/@@ERR
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException

from ..app import WORKSPACE, _NO_WINDOW
# WEB 在 _common/paths.py：这个模块以前直接用 WEB 却没导入，/api/build 一直 500
# （前端读不到构建时间就算了，但排查「改了没生效」时正好少了这个凭据）
from .._common.paths import WEB

router = APIRouter()

# ---------------- TensorRT 引擎（编译/状态） ----------------
_engine_job = {"running": False, "name": "", "log": [], "error": "", "done": False}

# 引擎页的「下载」：缺 onnx 的模型从 weights 镜像（默认是 weights-1227 这个
# GitHub prerelease）拉权重文件，下完 onnx 出现，按钮自动变回「编译」。
_engine_dl_job = {"running": False, "name": "", "files": [], "pct": 0, "line": "", "error": ""}
_engine_dl_lock = threading.Lock()
DEFAULT_WEIGHTS_MIRROR = "https://github.com/CaijiPlayer258/DeepFaceLab-PyTorch/releases/download/weights-1227"


def _engine_roots():
    """能找 onnx 的根目录：工作区 → weights/ 平铺根 → 仓库根。

    4.0 仓库（parents[4]/DeepFaceLab-PyTorch）不再兜底：权重已经全部平铺在
    <仓库>/weights/ 下，继续认 4.0 只会把「没下载」报成「找到了」。
    """
    from .._paths import weights_dir
    return [WORKSPACE, weights_dir(), Path(__file__).resolve().parents[3]]


def _engines_verify_all():
    """启动时在后台把引擎状态核一遍（md5 + SM），不阻塞启动。"""
    try:
        from ..backend_models.engines import status as _st
        _st(WORKSPACE, _engine_roots())
    except Exception:
        pass


@router.get("/api/build")
def api_build():
    """界面构建时间：拿 app.js / app.css / index.html 的最新修改时间。

    用途是把"你看到的到底是哪一版"变成可核对的事实 —— 之前排查样式问题时
    反复在猜客户端有没有重载。页面右下角会显示这个时间。
    """
    # app.js 已经拆成 js/app/*.js 由后端拼接：构建时间必须取这些分片的**最大** mtime，
    # 否则只改 JS 不会动这个时间戳 —— 正好是排查「改了没生效」时最需要它准的地方。
    files = [WEB / "index.html", WEB / "css" / "app.css"]
    best = 0.0
    names = {}
    for f in files:
        try:
            m = f.stat().st_mtime
        except Exception:
            continue
        names[f.name] = int(m)
        best = max(best, m)
    try:
        js_dir = WEB / "js" / "app"
        js_best = max((q.stat().st_mtime for q in js_dir.glob("*.js")), default=0.0)
        if js_best:
            names["js/app/*.js"] = int(js_best)
            best = max(best, js_best)
    except Exception:
        pass
    return {"ts": int(best),
            "iso": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(best)) if best else "",
            "files": names}


@router.get("/api/engines")
def engines_status():
    from ..backend_models.engines import status as _st
    st = _st(WORKSPACE, _engine_roots())
    st["job"] = dict(_engine_job)
    with _engine_dl_lock:
        st["dl"] = dict(_engine_dl_job)
    return st


def _engine_build_worker(name: str):
    import subprocess
    import sys
    from ..backend_models.engines import status as _st, engine_path as _ep
    from ..backend_models.engines import MODEL_SPECS

    st = _st(WORKSPACE, _engine_roots())
    row = next((m for m in st["models"] if m["name"] == name), None)
    if not row or not row.get("onnx"):
        with _engine_job_lock:
            _engine_job.update({"running": False, "error": "找不到模型 " + name, "done": True})
        return
    from ..backend_models.engines import PROFILES, precision_for, calib_dirs

    # 精度按模型定，不是全局开关：遮罩编 int8、其余编 bf16（见 engines.INT8_MODELS）。
    # 以前这里写死 --bf16，于是界面上永远编不出 int8 —— 而运行时的 ("int8","bf16")
    # 就一直是一张空头支票。
    prec = precision_for(name)
    eng = _ep(WORKSPACE, name, row["onnx"], st["sm"], precision=prec)
    if eng is None:
        with _engine_job_lock:
            _engine_job.update({"running": False, "error": "没有可用的 GPU", "done": True})
        return

    cmd = [sys.executable, str(Path(__file__).resolve().parents[1] / "backend_models" / "trt_build.py"),
           "--onnx", row["onnx"], "--out", str(eng), "--name", name]
    if prec == "int8":
        _dirs = calib_dirs(WORKSPACE)
        if not _dirs:
            with _engine_job_lock:
                _engine_job.update({"running": False, "done": True, "pct": 0,
                                    "error": "没有校准集：workspace/data_dst/aligned 与 "
                                             "data_src/aligned 都是空的（INT8 要用真实对齐脸校准）"})
            return
        cmd += ["--int8", "--calib-n", "200", "--calib-cache", str(eng) + ".calib.cache"]
        for _d in _dirs:
            cmd += ["--calib-dir", _d]
    else:
        cmd += ["--bf16"]
    prof = PROFILES.get(name)
    if prof:
        cmd += ["--profile", ";".join(",".join(str(v) for v in p) for p in prof)]
    with _engine_job_lock:
        _engine_job.update({"running": True, "name": name, "log": ["开始编译 " + name + "（" + prec + "）"],
                            "error": "", "done": False, "pct": 0, "precision": prec})
    try:
        # encoding 必须显式给 utf-8：Windows 默认按 GBK 解 trt_build.py 的 UTF-8 中文输出，
        # 读到「· 解析」这种字节就抛 UnicodeDecodeError —— 编译器本身编完了，界面却报「失败」。
        # 和其它子进程（runctl.py:229/521、backend_oneshot/convert.py）保持同一口径。
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace",
                                bufsize=1, creationflags=_NO_WINDOW)
        for line in proc.stdout:
            line = line.strip()
            if line.startswith("@@P "):
                with _engine_job_lock:
                    try:
                        pct = int(line.split()[1])
                        _engine_job["pct"] = pct
                    except Exception:
                        pass
                    _engine_job["log"].append(line[4:])
                    _engine_job["log"] = _engine_job["log"][-40:]
            elif line.startswith("@@OK "):
                with _engine_job_lock:
                    _engine_job["log"].append("完成: " + Path(line[5:]).name)
            elif line.startswith("@@ERR "):
                with _engine_job_lock:
                    _engine_job["error"] = line[6:]
                    _engine_job["log"].append("失败: " + line[6:])
        proc.wait()
    except Exception as e:
        with _engine_job_lock:
            _engine_job["error"] = "%s: %s" % (type(e).__name__, e)
    with _engine_job_lock:
        _engine_job["running"] = False
        _engine_job["done"] = True


_engine_job_lock = threading.Lock()


@router.post("/api/engines/build")
def engines_build(payload: dict | None = None):
    payload = payload or {}
    name = str(payload.get("name") or "").strip()
    if not name:
        raise HTTPException(400, "缺少 name")
    with _engine_job_lock:
        if _engine_job.get("running"):
            raise HTTPException(409, "已有编译任务在跑：" + str(_engine_job.get("name")))
        _engine_job.update({"running": True, "name": name, "log": [], "error": "", "done": False, "pct": 0})
    threading.Thread(target=_engine_build_worker, args=(name,), daemon=True).start()
    return {"ok": True, "name": name}


def _engine_dl_worker(name, files, url_base):
    """工作线程：跑 modelhub.fetch --file ...，把等到的 onnx 落进 weights/。"""
    import re
    import subprocess
    import sys
    from .._paths import weights_dir

    engine = Path(__file__).resolve().parents[2] / "engine"
    cmd = [sys.executable, "-u", "-m", "modelhub.fetch"]
    for f in files:
        cmd += ["--file", f]
    if url_base:
        cmd += ["--url-base", url_base]
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["DFL_WEIGHTS_DIR"] = str(weights_dir())
    err = ""
    proc = None
    rc = None
    try:
        proc = subprocess.Popen(cmd, cwd=str(engine), env=env,
                                stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace",
                                bufsize=1, creationflags=_NO_WINDOW)
        for raw in proc.stdout or []:
            line = str(raw or "").strip()
            if not line:
                continue
            m = re.search(r"(\d+(?:\.\d+)?)\s*%", line)
            with _engine_dl_lock:
                if m:
                    try:
                        _engine_dl_job["pct"] = int(float(m.group(1)))
                    except Exception:
                        pass
                _engine_dl_job["line"] = line[:300]
            if ("失败：" in line or "✗" in line or "Traceback" in line) and not err:
                err = line[:300]
        rc = proc.wait()
    except Exception as ex:
        err = err or ("下载进程没能起来：%s" % ex)
    finally:
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass
        if rc is None:
            try:
                rc = proc.wait(timeout=5) if proc is not None else -1
            except Exception:
                rc = -1
        if rc != 0 and not err:
            err = "下载进程退出码 %s" % rc
        with _engine_dl_lock:
            _engine_dl_job.update(running=False, error=err[:300],
                                  pct=(100 if (rc == 0 and not err) else _engine_dl_job.get("pct") or 0))


@router.post("/api/engines/download")
def engines_download(payload: dict | None = None):
    """{name, url_base?} → 后台下载这个模型缺的权重文件（weights/ 里的 onnx）。

    不传 url_base 用默认镜像（weights-1227 release）；设置 → 权重包 里填过镜像的话
    前端会把那个 value 传进来。只负责把文件下到 weights/，下载完 onnx 出现后
    引擎页那一行自动变回「编译」按钮（不自动编）。
    """
    payload = payload or {}
    name = str(payload.get("name") or "").strip()
    if not name:
        raise HTTPException(400, "缺少 name")
    raw_base = payload.get("url_base")
    url_base = str(raw_base or "").strip() or os.environ.get("DFL_WEIGHTS_MIRROR") or DEFAULT_WEIGHTS_MIRROR
    low = url_base.lower()
    if not (low.startswith("http://") or low.startswith("https://")) \
            or any(c in url_base for c in "\r\n\t "):
        raise HTTPException(400, "url_base 必须是 http(s):// 开头的镜像地址：%r" % url_base)

    from ..backend_models.engines import status as _st
    st = _st(WORKSPACE, _engine_roots())
    row = next((m for m in st["models"] if m["name"] == name), None)
    if row is None:
        raise HTTPException(404, "没有这个引擎模型：" + name)
    files = row.get("weight_files") or []
    if not files:
        raise HTTPException(400, "这个模型没有可下载的权重文件（weights/manifest.json 里找不到）：" + name)
    with _engine_dl_lock:
        if _engine_dl_job.get("running"):
            raise HTTPException(409, "已有下载任务在跑：" + str(_engine_dl_job.get("name")))
        _engine_dl_job.update(running=True, name=name, files=list(files), pct=0,
                              line="准备下载 …", error="")
    threading.Thread(target=_engine_dl_worker, args=(name, list(files), url_base), daemon=True).start()
    return {"ok": True, "name": name, "files": list(files), "url_base": url_base}


# 启动时后台核对一次引擎状态（md5 + SM 对不上会被标成过期/未编译）。
# 原来在 backend_models/trt.py 末尾 —— 那个文件已拆空并删除，线程挪到这里（它是引擎自己的事）。
threading.Thread(target=_engines_verify_all, daemon=True).start()
