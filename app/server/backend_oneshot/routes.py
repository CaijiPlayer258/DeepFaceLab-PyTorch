# -*- coding: utf-8 -*-
"""数据集体检（One Shot）（从 app.py 拆出）。"""
from __future__ import annotations

import asyncio
import atexit
import base64
import io
import json
import os
import queue
import re
import subprocess as _sp
import threading
import time
from pathlib import Path

import numpy as np

from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import FileResponse, StreamingResponse

from ..app import (WORKSPACE, _DFL_ROOT, _NO_WINDOW, _dhash, _lap_var, _list_images, app)
from .._common.paths import engine_python as _engine_python
from ..backend_extract import dataset_fast as FF
from .. import _occlusion as OCC

router = APIRouter()

# ---------------- 数据集体检（One Shot） ----------------
# 扫描在 **4.0 的 python** 里跑（_scan_runner.py）：
#   ① 那边带着完整的 numpy/cv2/numba，4.1 只负责起进程、转进度
#   ② 以后人脸 embedding / 聚类也能接在同一条流水线上
# 协议：@@P <done> <total> <stage> 进度、@@R <json> 结果、@@ERR <msg> 错误。
_oneshot_job = {"running": False, "done": 0, "total": 0, "stage": "", "result": None,
                "error": None, "dir": "", "started": 0.0}
_oneshot_lock = threading.Lock()


# ---------------- 数据集目录解析 / 计数（唯一口径） ----------------
def _norm_target(target) -> str:
    """数据集目录 → 可以喂给 Path 的字符串。

    两种写法都支持：
      · **绝对路径**（C:/Users/.../aligned、D:/素材/x）—— 原样返回。
        用户的素材完全可能在 Tencent Files、移动硬盘、别的盘上，
        没有理由强迫它待在 workspace 里。
      · **workspace 下的相对目录**（data_src、data_src/aligned）—— 原样返回，
        由 _resolve_root 拼到 WORKSPACE 上。

    以前这里无条件拒绝任何含冒号或 absolute 的输入，前端也因此加了一条
    「有盘符就丢回 data_src」的兜底（01-dataset.js:214）。结果是用户填
    C:/Users/.../aligned 时，界面报「目录不存在：<workspace>/data_src」——
    一个跟输入毫无关系的路径。这条限制没有安全意义（用户自己的机器、
    自己的目录），纯粹是早期只考虑了 workspace 内部布局。

    仍然拒绝：相对路径里的 .. 越级。
    """
    s = str(target or "data_src").strip().strip('"“”').strip()
    if not s:
        return "data_src"
    s = s.replace("\\", "/").rstrip("/")
    if not s:
        return "data_src"
    # 绝对路径原样返回（盘符 C:/x、C:x，或 UNC //server/share）。
    # 以前这里无条件拒绝，导致用户填自己盘上的 aligned 目录时，
    # 前端把值丢回 data_src，界面报一个跟输入毫无关系的路径。
    if os.path.isabs(s) or (len(s) >= 2 and s[1] == ":") or s.startswith("//"):
        return s
    if ".." in s.split("/"):
        raise HTTPException(400, "非法的数据集目录: " + s)
    return s


# 目录清单缓存：key = 目录路径, value = (mtime_ns, files, skipped)。
# 以前 /api/dataset/count 一次请求要扫三遍同一个目录（_resolve_root 判空一遍、
# _count_payload 数一遍、skipped_subdirs 再一遍）—— data_dst/aligned 四万份对齐图，
# 单次就是 1~2 秒，前端在这期间只能干等，看起来就是「读文件时整屏卡住」。
# 目录 mtime 变（增删文件）即失效，语义和 _count_images 的缓存一致。
_LIST_CACHE: dict = {}


def _list_cached(root):
    key = str(root)
    try:
        stamp = root.stat().st_mtime_ns
    except OSError:
        stamp = 0
    hit = _LIST_CACHE.get(key)
    if hit and hit[0] == stamp:
        return hit[1], hit[2]
    files = FF.list_images(root)
    skipped = FF.skipped_subdirs(root)
    _LIST_CACHE[key] = (stamp, files, skipped)
    return files, skipped


def _resolve_root(target):
    """数据集目录名 → 真正要处理的目录，返回 (root, redirected)。

    **aligned 兜底只在用户选的就是项目根时生效。** 以前是无条件优先 aligned：
    用户在 data_src/1 里点「人脸身份」，程序转头去聚 data_src/aligned 的 1203 张，
    跟他自己数的 670 张对不上（和 app.py: _count_images 注释里那次 rglob
    报 1204 张是同一类「数的是别的目录」的坑）。
    判据只有一条：**这一层自己有图，就按它；自己没图，才下探 aligned。**
    """
    _t = _norm_target(target)
    # 绝对路径直接用；相对路径才拼到 WORKSPACE 下。
    _p = Path(_t)
    root = _p if _p.is_absolute() else (WORKSPACE / _t)
    if not root.is_dir():
        raise HTTPException(404, "目录不存在：%s" % root)
    redirected = False
    aligned = root / "aligned"
    if aligned.is_dir() and not _list_cached(root)[0]:
        root, redirected = aligned, True
    return root, redirected


def _count_payload(root, target, redirected):
    """一处算完，UI 和引擎共用：这一层有几张、哪些子目录被跳过。"""
    files, skipped = _list_cached(root)
    return {"ok": True, "target": target, "dir": str(root),
            "redirected_to_aligned": bool(redirected),
            "count": len(files), "n_files": len(files),
            "recursive_would_be": len(files) + sum(s["images"] for s in skipped),
            "skipped_dirs": [s for s in skipped if s["images"]]}


@router.post("/api/dataset/count")
def dataset_count(payload: dict = None):
    """**只数这一层**：前端/进度条一律用这个数，别再自己数。

    以前 UI 用 /api/state 里的 datasets.src.count 预填 —— 那个数永远数的是
    data_src/aligned，选中 data_src/1 也照样显示 1203 张（实际聚类 670 张）。
    """
    payload = payload or {}
    target = _norm_target(payload.get("dir") or "data_src")
    root, redirected = _resolve_root(target)
    return _count_payload(root, target, redirected)


@router.post("/api/dataset/oneshot")
def dataset_oneshot(payload: dict):
    payload = payload or {}
    target = _norm_target(payload.get("dir") or "data_src")
    root, _redirected = _resolve_root(target)

    with _oneshot_lock:
        if _oneshot_job["running"]:
            raise HTTPException(409, "已经在扫了")

    level = str(payload.get("level") or "strict")
    score_pct = float(payload.get("score_pct", 5.0) if payload.get("score_pct") is not None else 5.0)
    bucket_floor = int(payload.get("bucket_floor", 0) or 0)
    total_files = len(_list_images(root))

    with _oneshot_lock:
        _oneshot_job.update({"running": True, "done": 0, "total": total_files,
                             "stage": "scan", "result": None, "error": None,
                             "dir": target, "started": time.time()})

    def _work():
        import subprocess
        py = _engine_python()
        runner = Path(__file__).resolve().parents[1] / "backend_extract" / "scan_runner.py"
        if not py.is_file() or not runner.is_file():
            with _oneshot_lock:
                _oneshot_job["running"] = False
                _oneshot_job["error"] = "找不到引擎 python 或 _scan_runner.py"
            return
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        cmd = [str(py), str(runner), "--dir", str(root),
               "--level", level,
               "--score-pct", str(score_pct), "--bucket-floor", str(bucket_floor)]
        try:
            proc = subprocess.Popen(cmd, cwd=str(_DFL_ROOT), env=env,
                                    creationflags=_NO_WINDOW,
                                    stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    text=True, encoding="utf-8", errors="replace", bufsize=1)
            for line in proc.stdout:
                line = line.rstrip("\n")
                if line.startswith("@@P "):
                    parts = line.split()
                    if len(parts) >= 3:
                        with _oneshot_lock:
                            _oneshot_job["done"] = int(parts[1])
                            _oneshot_job["total"] = int(parts[2])
                            if len(parts) >= 4:
                                _oneshot_job["stage"] = parts[3]
                elif line.startswith("@@ERR "):
                    with _oneshot_lock:
                        _oneshot_job["error"] = line[6:]
                elif line.startswith("@@R "):
                    try:
                        data = json.loads(line[4:])
                    except Exception as e:
                        with _oneshot_lock:
                            _oneshot_job["error"] = "结果解析失败: %s" % e
                        continue
                    with _oneshot_lock:
                        _oneshot_job["result"] = data
            proc.wait()
            with _oneshot_lock:
                _oneshot_job["running"] = False
                if _oneshot_job["result"] is None and not _oneshot_job["error"]:
                    _oneshot_job["error"] = "扫描进程退出码 %s" % proc.returncode
        except Exception as e:
            with _oneshot_lock:
                _oneshot_job["running"] = False
                _oneshot_job["error"] = "%s: %s" % (type(e).__name__, e)

    threading.Thread(target=_work, daemon=True).start()
    return {"ok": True, "total": total_files}


@router.get("/api/dataset/oneshot/status")
def dataset_oneshot_status():
    with _oneshot_lock:
        j = dict(_oneshot_job)
    j["elapsed"] = round(time.time() - j["started"], 1) if j.get("started") else 0
    return j


_FACEID_PROGRESS = {"path": ""}


@router.get("/api/dataset/faceid/progress")
def faceid_progress():
    """读引擎进程写的进度文件：stage=embed/cluster/done, done/total。"""
    # 不依赖内存里的路径（路由模块可能被导入两次）：直接找最新的进度文件
    import glob
    cands = sorted(glob.glob(str(WORKSPACE / "_faceid_*.json")) +
                   glob.glob(str(WORKSPACE / "_dsprog_*.json")),
                   key=os.path.getmtime, reverse=True)
    if not cands:
        return {"ok": False}
    try:
        with open(cands[0], "r", encoding="utf-8", errors="replace") as f:
            d = json.load(f)
        # 超过 5 分钟没更新就当过期，别让 UI 一直读旧值
        if time.time() - os.path.getmtime(cands[0]) > 3600:
            return {"ok": False}
        d["ok"] = True
        return d
    except Exception:
        return {"ok": False}


def _ds_progress_writer(stage, total):
    """写一份扫描进度文件（和 faceid 那套同一个约定），返回 put(done)。"""
    import json as _j
    import os as _o
    import time as _t

    path = WORKSPACE / ("_dsprog_%d.json" % _o.getpid())
    try:
        if path.exists():
            path.unlink()          # 上一轮留下的 finished 状态会让 UI 一进来就显示 100%
    except Exception:
        pass
    last = [_t.time()]

    def put(done, total_n=None, stage_name=None):
        now = _t.time()
        # 每 150ms 写一次就够前端 400ms 轮询看了，别把磁盘写爆
        if done < (total_n or total) and now - last[0] < 0.15:
            return
        last[0] = now
        try:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(_j.dumps({"stage": stage_name or stage, "done": int(done),
                                     "total": int(total_n or total)}, ensure_ascii=False),
                           encoding="utf-8", errors="replace")
            _o.replace(str(tmp), str(path))
        except Exception:
            pass

    put(0)
    return put


# ---------------- 人脸身份：常驻引擎进程（一次加载、多次复用） ----------------
# 以前每点一次「人脸身份」就 subprocess.run 一个全新的引擎 python：
#   冷启动 + import torch/tensorrt + 反序列化 ~9.6 MB 的 TRT 引擎 ≈ 3.5~4.5 s，
#   而真正干活（670 张 ArcFace 特征 + 聚类）只要 0.3~0.5 s。
# 现在起一个常驻进程，用 stdin/stdout 的 JSON 行协议喂请求，引擎只加载一次；
# 第一次也可以提前付（prewarm，和 /api/merge/preview/warm 一个套路）。
_faceid_proc = {"proc": None, "q": None, "lock": threading.Lock(), "boot_ms": None,
                "warm_ms": None, "provider": "", "requests": 0, "error": "",
                "ready": False, "warming": False, "engine_ms": None}
_faceid_spawn_lock = threading.Lock()


def _faceid_alive() -> bool:
    p = _faceid_proc.get("proc")
    try:
        return bool(p is not None and p.poll() is None)
    except Exception:
        return False


def _faceid_reader(proc, q):
    """把引擎进程的 stdout 一行行塞进队列 —— readline() 没有超时，会卡死工作线程。"""
    try:
        for line in proc.stdout:
            q.put(line)
    except Exception:
        pass
    finally:
        q.put(None)


def _faceid_reset(reason: str = ""):
    """丢掉当前进程（下次请求会重新起一个）。"""
    proc = _faceid_proc.get("proc")
    _faceid_proc.update({"proc": None, "q": None, "ready": False, "warming": False})
    if reason:
        _faceid_proc["error"] = reason
    if proc is not None:
        try:
            proc.kill()
        except Exception:
            pass


def _faceid_spawn():
    """起常驻引擎进程（已有活的就复用）。**必须**在 _faceid_proc["lock"] 里调。"""
    if _faceid_alive():
        return _faceid_proc["proc"]
    with _faceid_spawn_lock:
        if _faceid_alive():
            return _faceid_proc["proc"]
        py = _engine_python()
        if not py.is_file():
            raise RuntimeError("找不到引擎 python: %s" % py)
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        t0 = time.time()
        proc = _sp.Popen([str(py), "-m", "server._faceid_cli", "--serve"],
                         cwd=str(Path(__file__).resolve().parents[2]), env=env,
                         creationflags=_NO_WINDOW,
                         stdin=_sp.PIPE, stdout=_sp.PIPE, stderr=_sp.DEVNULL,
                         text=True, encoding="utf-8", errors="replace", bufsize=1)
        q = queue.Queue()
        threading.Thread(target=_faceid_reader, args=(proc, q), daemon=True,
                         name="faceid-out").start()
        _faceid_proc.update({"proc": proc, "q": q, "error": "", "ready": False,
                             "boot_ms": int((time.time() - t0) * 1000)})
        return proc


def _faceid_exchange(req: dict, timeout: float = 1800.0) -> dict:
    """发一条请求、收一条结果。协议：@@R <json> 结果 / @@W <json> 预热完成 / @@ERR <msg>。

    进程是单线程的，请求必须排队。但**预热里可能在建引擎（75 秒）**，
    这时候宁可让调用方退回一次性 subprocess（约 2 秒），也不要让点击等 75 秒。
    """
    wait = 1.0 if _faceid_proc.get("warming") else 300.0
    if not _faceid_proc["lock"].acquire(timeout=wait):
        raise RuntimeError("引擎进程正忙（预热/上一次聚类还没结束）")
    try:
        proc = _faceid_spawn()
        q = _faceid_proc["q"]
        try:
            proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            proc.stdin.flush()
        except Exception as e:
            _faceid_reset("%s: %s" % (type(e).__name__, e))
            raise RuntimeError("引擎进程写入失败: %s" % e)
        while True:
            try:
                line = q.get(timeout=timeout)
            except queue.Empty:
                _faceid_reset("引擎进程 %d 秒没有响应" % int(timeout))
                raise RuntimeError("人脸身份引擎超时（%d 秒）" % int(timeout))
            if line is None:
                code = proc.poll()
                err = _faceid_proc.get("error") or ""
                _faceid_reset(err or "引擎进程退出（%s）" % code)
                raise RuntimeError(err or "人脸身份引擎进程意外退出（%s）" % code)
            line = line.strip()
            if line.startswith("@@R "):
                _faceid_proc["requests"] += 1
                data = json.loads(line[4:])
                # 跑成功就说明引擎已经在常驻进程里加载好了 —— 后面点击不再付初始化
                _faceid_proc.update({"ready": True,
                                     "provider": data.get("provider") or _faceid_proc.get("provider") or "",
                                     "engine_ms": data.get("ms_engine_load")})
                return data
            if line.startswith("@@W "):
                try:
                    info = json.loads(line[4:])
                except Exception:
                    info = {}
                _faceid_proc.update({"ready": True, "warming": False,
                                     "warm_ms": info.get("ms"),
                                     "engine_ms": info.get("ms"),
                                     "provider": info.get("provider") or ""})
                return info
            if line.startswith("@@ERR "):
                raise RuntimeError(line[6:])
            # 其它行是引擎自己的 print，忽略
    finally:
        try:
            _faceid_proc["lock"].release()
        except RuntimeError:
            pass


def _faceid_warm(timeout: float = 900.0) -> dict:
    """把引擎加载（反序列化 / 建会话）提前做掉，之后的点击几乎零等待。"""
    _faceid_proc["warming"] = True
    try:
        return _faceid_exchange({"cmd": "warm"}, timeout=timeout)
    finally:
        _faceid_proc["warming"] = False


def _faceid_prewarm_async() -> bool:
    """后台预热；已经在预热/已经热了就返回 False。"""
    if _faceid_proc.get("ready") and _faceid_alive():
        return False
    if _faceid_proc.get("warming"):
        return False

    def _work():
        try:
            _faceid_warm()
        except Exception as e:
            _faceid_proc["error"] = "%s: %s" % (type(e).__name__, e)

    threading.Thread(target=_work, daemon=True, name="faceid-warm").start()
    return True


def _faceid_one_shot(root, eps, min_samples, merge_sim, prog) -> dict:
    """兜底：进程起不来时还是走一次性的 subprocess（慢，但一定能跑）。"""
    py = _engine_python()
    cmd = [str(py), "-m", "server._faceid_cli", "--dir", str(root),
           "--eps", str(eps), "--min-samples", str(min_samples),
           "--merge", str(merge_sim)]
    if prog:
        cmd += ["--progress", str(prog)]
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    proc = _sp.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=3600,
                   cwd=str(Path(__file__).resolve().parents[2]), env=env,
                   creationflags=_NO_WINDOW)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        raise HTTPException(500, "人脸身份推理失败: " + (detail[-1] if detail else "unknown"))
    return json.loads(proc.stdout.strip().splitlines()[-1])


@router.post("/api/dataset/faceid/prewarm")
def faceid_prewarm(payload: dict = None):
    """预热：起常驻进程并把 ArcFace 引擎加载好（不阻塞，进度看 /api/dataset/faceid/warm）。"""
    payload = payload or {}
    t = time.time()
    started = _faceid_prewarm_async()
    return {"ok": True, "started": bool(started), "ready": bool(_faceid_proc.get("ready")),
            "warming": bool(_faceid_proc.get("warming")),
            "ms": int((time.time() - t) * 1000),
            "alive": _faceid_alive()}


@router.get("/api/dataset/faceid/warm")
def faceid_warm_status():
    return {"ok": True, "ready": bool(_faceid_proc.get("ready")),
            "warming": bool(_faceid_proc.get("warming")),
            "alive": _faceid_alive(), "boot_ms": _faceid_proc.get("boot_ms"),
            "engine_ms": _faceid_proc.get("engine_ms"), "warm_ms": _faceid_proc.get("warm_ms"),
            "provider": _faceid_proc.get("provider") or "",
            "requests": _faceid_proc.get("requests"), "error": _faceid_proc.get("error") or ""}


atexit.register(_faceid_reset)


@router.post("/api/dataset/merge-subdirs")
def dataset_merge_subdirs(payload: dict):
    """把一级子目录里的图片搬回 aligned 根目录（照搬 4.0 的「合并子文件夹」）。

    4.0 的做法（FacesetProcessor/Filter.py: merge_subfolders_to_aligned）：
      * 只看**一级**子目录，不递归；
      * 冲突直接覆盖（move /y）；
      * 原本就空的目录保留，搬空的目录删掉。
    这里多一条：跳过 _trash（我们自己的回收站，合回来等于撤销过滤）。
    """
    import shutil as _sh

    target = _norm_target(payload.get("dir") or "data_src")
    root, _redirected = _resolve_root(target)

    exts = {".jpg", ".jpeg", ".png", ".bmp"}

    def _skip(d):
        """_trash 是回收站、点开头是缓存，两者都不动；其余（含 _by_id）都算待合并。"""
        n = d.name.lower()
        return n.startswith("_trash") or d.name.startswith(".")

    # 递归收集所有层级的子目录。4.0 只处理一层，但用户真正会遇到的正是
    # aligned/_by_id/g00 这种多套一层的情况 —— 只扫一层等于什么都没做。
    subdirs = []
    stack = [d for d in root.iterdir() if d.is_dir() and not _skip(d)]
    while stack:
        d = stack.pop()
        subdirs.append(d)
        try:
            stack.extend(x for x in d.iterdir() if x.is_dir() and not _skip(x))
        except OSError:
            pass
    if not subdirs:
        return {"ok": True, "merged": 0, "conflicts": 0, "renamed": 0, "errors": 0,
                "removed": [], "kept_empty": [], "dirs": 0}

    def imgs(d):
        try:
            return [f for f in d.iterdir() if f.is_file() and f.suffix.lower() in exts]
        except OSError:
            return []

    # 整棵子树里一张图都没有的目录视为「用户自己建的空壳」，保留不动
    def has_images_under(d):
        if imgs(d):
            return True
        try:
            return any(has_images_under(x) for x in d.iterdir() if x.is_dir() and not _skip(x))
        except OSError:
            return False

    # 「用户自己建的空壳」= 子树里没图、自己也一个文件都没有；这种保留。
    # 只剩 .cache/ 的那种是我们自己的扫描缓存留下的空壳，要清掉。
    def has_files_under(d):
        try:
            return any(x.is_file() for x in d.rglob("*"))
        except OSError:
            return True
    keep = set()
    for d in subdirs:
        if not has_images_under(d) and not has_files_under(d):
            keep.update([d] + [x for x in subdirs if d in x.parents])

    files = [f for d in subdirs for f in imgs(d)]

    merged = conflicts = renamed = errors = 0
    for f in files:
        dst = root / f.name
        if dst.exists():
            # 4.0 是 move /y 直接盖掉；这里改成加后缀保留，避免两个不同文件同名时静默丢数据
            k2 = 1
            while dst.exists():
                dst = root / ("%s_%d%s" % (Path(f.name).stem, k2, Path(f.name).suffix))
                k2 += 1
            renamed += 1
        if _move_file(f, dst):
            merged += 1
        else:
            errors += 1

    removed = []
    # 从最深的开始删，父目录才有机会也跟着空掉
    for d in sorted(subdirs, key=lambda x: len(x.parts), reverse=True):
        if d in keep:
            continue
        try:
            d.rmdir()                      # 非空会抛，正好跳过
        except OSError:
            # 只剩我们自己写的缓存目录（.cache / __pycache__）时也删掉：
            # 里面的特征缓存对应的是已被搬走的文件，留着没用，还会挡住空目录清理
            try:
                rest = [x for x in d.iterdir() if x.name not in ("__pycache__",)]
                if not rest:
                    for x in d.iterdir():
                        _sh.rmtree(str(x), ignore_errors=True)
                    d.rmdir()
                    removed.append(d.name)
            except OSError:
                pass
        except OSError:
            pass

    return {"ok": True, "merged": merged, "conflicts": conflicts, "renamed": renamed,
            "removed": removed, "kept_empty": sorted({d.name for d in keep}),
            "dirs": len(subdirs)}


def _unavailable(cap: str, st: dict, root) -> dict:
    """能力没装：回一份「状态」，别用 409 让界面以为出错。

    形状和正常扫描结果对齐（total/hits/count 都在），前端不用为它写一套分支：
    看到 unavailable=true 就提示「未安装 + 怎么装」，并且绝不进入移动文件那一步。
    """
    st = st or {}
    return {
        "ok": False, "unavailable": True, "capability": cap,
        "reason": st.get("reason") or "", "install": st.get("install") or "",
        "status": st,
        "total": 0, "count": 0, "hits": [],
        "unreadable": [], "info": {},
        "dir": str(root), "n_files": 0,
        "redirected_to_aligned": False, "skipped_dirs": [],
    }


@router.post("/api/dataset/scan")
def dataset_scan(payload: dict):
    """只统计不落盘：返回会被处理掉的文件清单。

    走 _dataset_fast：一次解码同时算 dhash / 清晰度 / 直方图，线程池并发，
    去重是向量化汉明距离（旧实现是 Python 双层循环，慢两个数量级）。
    """
    mode = payload.get("mode", "blur")
    target = _norm_target(payload.get("dir") or "data_src")
    root, redirected = _resolve_root(target)

    # 唯一口径：这一层的图（不递归、不进 _trash/_masks/分组目录）
    files = FF.list_images(root)
    total = len(files)
    if mode in ("blur", "repeated"):
        # blur / repeated 也走真进度：每算完一张写一次进度文件
        _put = _ds_progress_writer("embed", total)
        recs, bad = FF.extract_cached(root, files, workers=int(payload.get("workers") or 8),
                                      progress=_put)
    else:
        # 人脸身份 / 错脸在各自那条路上算，不用为了 dhash 再全量解码一遍
        # （670 张多花约 1 秒，而且和人脸聚类毫无关系）
        _put = (lambda *a, **k: None)
        recs, bad = [], []
    hits = [{"name": n, "score": 0, "bad": True} for n in bad]     # 坏图在任何模式下都要清掉

    if mode == "blur":
        # 4.0 语义：按本数据集分位淘汰最差的一批（payload.percent，默认 10%）
        pct = float(payload.get("percent", 10.0)) / 100.0
        vals = [r["sharp"] for r in recs]
        thr = FF.percentile_cut(vals, pct)
        for r in recs:
            if r["sharp"] < thr:
                hits.append({"name": r["name"], "score": round(r["sharp"], 4)})
        info = {"threshold": round(thr, 4), "percent": pct * 100}
    elif mode == "repeated":
        sim = float(payload.get("similarity", 0.98))
        dup = FF.find_duplicates([r["dhash"] for r in recs], sim)
        for i, d in enumerate(dup):
            if d >= 0:
                hits.append({"name": recs[i]["name"], "score": round(1.0 - 0.0, 4),
                             "dup_of": recs[d]["name"]})
        info = {"similarity": sim}
    elif mode == "faceid":
        # 需要 onnxruntime + TRT，只能在 engine 环境跑 —— 常驻进程（见 _faceid_exchange）
        eps = float(payload.get("eps", 0.40))
        min_samples = int(payload.get("min_samples", 2))
        merge_sim = float(payload.get("merge") or 0.45)
        _prog = WORKSPACE / ("_faceid_%d.json" % os.getpid())
        try:
            if _prog.exists():
                _prog.unlink()
        except Exception:
            pass
        _FACEID_PROGRESS["path"] = str(_prog)
        t_fid = time.time()
        warm_before = bool(_faceid_proc.get("ready"))
        try:
            data = _faceid_exchange({"dir": str(root), "eps": eps, "min_samples": min_samples,
                                     "merge": merge_sim, "progress": str(_prog)})
            worker = "resident"
        except Exception as e:
            # 常驻进程崩了就退回一次性 subprocess（慢，但结果一样）
            try:
                data = _faceid_one_shot(root, eps, min_samples, merge_sim, _prog)
                worker = "one-shot(%s)" % type(e).__name__
            except HTTPException:
                raise
            except Exception as e2:
                raise HTTPException(500, f"人脸身份推理启动失败: {e2}")
        # 引擎真正处理了几张：以引擎自己的 total 为准（和上面的 count 同源）
        n_engine = int(data.get("total") or data.get("n_files") or len(files))
        total = n_engine
        # 命中项由「按身份分文件夹」决定，这里不再另算
        info = {"clusters": data.get("clusters", {}), "noise": data.get("noise", 0),
                "main": data.get("main"), "per_cluster": data.get("per_cluster"),
                "eps": eps, "min_samples": min_samples,
                "ms_extract": data.get("ms_extract"), "ms_cluster": data.get("ms_cluster"),
                "provider": data.get("provider"),
                # 核对用的三件事：数的是哪个目录、引擎吃到几张、引擎是谁
                "dir": str(root), "n_files": n_engine,
                "n_clustered": len(data.get("assign") or []),
                "ms_engine_load": data.get("ms_engine_load"),
                "engine_rebuilt": data.get("engine_rebuilt"),
                "warm_before": warm_before, "worker": worker,
                "ms_total": int((time.time() - t_fid) * 1000)}

        # 「按身份分文件夹」：每个身份簇一个目录，全部移动（和老逻辑一致）
        _assign = data.get("assign", [])
        groups_n = len({int(it.get("cluster", -1)) for it in _assign if int(it.get("cluster", -1)) >= 0})
        if payload.get("split_by_identity"):
            base = root          # 扁平放在 aligned 下：id001 / id002 / … / noise
            base.mkdir(exist_ok=True)
            moved, by_dir = 0, {}
            for it in data.get("assign", []):
                nm = it.get("file")
                cid = int(it.get("cluster", -1))
                if not nm:
                    continue
                # 组号从 1 开始，宽度至少 3 位（id001），组数超过 999 时自动加宽
                width = max(3, len(str(max(1, groups_n))))
                name = (("id%0" + str(width) + "d") % (cid + 1)) if cid >= 0 else "noise"
                d = base / name
                d.mkdir(exist_ok=True)
                src = root / nm
                if not src.exists():
                    continue
                dst = d / nm
                k2 = 1
                while dst.exists():
                    dst = d / ("%s_%d%s" % (Path(nm).stem, k2, Path(nm).suffix))
                    k2 += 1
                if _move_file(src, dst):
                    moved += 1
                    by_dir[name] = by_dir.get(name, 0) + 1
            info["split"] = {"dir": str(base), "moved": moved, "by_dir": by_dir, "groups": len(by_dir)}

    elif mode == "errface":
        # 68 点几何分类（xgboost）。数据集的 68 点必须是 2D106 真点；
        # 模板点数据集方差≈0，直接拒绝，避免"全部合格"的假阴性。
        from .. import _errface
        # 先看能力状态：模型/运行库没装是「没装」，不是「坏了」——
        # 以前一路走到 scan() 才抛 409「缺 errface_xgb.ubj」，点一下就像出故障。
        st = _errface.status()
        if not st.get("available"):
            return _unavailable("errface", st, root)
        res = _errface.scan(str(root), threshold=float(payload.get("threshold", 0.5)),
                            percent=float(payload.get("percent") or 0),
                            estimate=bool(payload.get("estimate", True)))
        if not res.get("ok") and res.get("unavailable"):
            return _unavailable("errface", res.get("status") or st, root)
        if not res.get("ok"):
            raise HTTPException(status_code=409, detail=res.get("error") or "错脸检测不可用")
        for h in res.get("hits", []):
            hits.append({"name": h["file"], "score": h["prob"], "prob": h["prob"]})
        info = {"counts": res.get("counts"), "stats": res.get("stats"),
                "variance": res.get("variance"), "threshold": res.get("threshold"),
                "skipped": res.get("skipped"), "skipped_n": res.get("skipped_n", 0),
                "estimated_n": res.get("estimated_n", 0)}
    else:
        raise HTTPException(status_code=400, detail="未知模式")

    if mode in ("blur", "repeated"):
        _put(total, total, "done")
    # ★ 以前这里是 hits[:5000]，而 count 是 len(hits)（真实命中数）。
    #
    #   前端拿到 d.hits 后直接用它做「移走」的清单，所以命中超过 5000 张时，
    #   无论扫描出多少，每次最多只能移 5000 张 —— 用户看到「命中 25633 张，
    #   正在移走…」，实际只动了 5000 张，剩下的要反复点。
    #
    #   截断的理由当年大概是怕响应体太大：25633 条路径 × 约 60 字节 ≈ 1.5 MB，
    #   本地 HTTP 传输完全不是问题（实测整包 JSON 也在几十毫秒内）。
    #   所以直接去掉截断，hits 和 count 保持一致。
    return {"total": total, "hits": hits, "count": len(hits),
            "unreadable": bad[:200], "info": info,
            # 数字来源一次性说清楚：数的是哪个目录、一层几张、跳过了哪些子目录
            "dir": str(root), "n_files": total,
            "redirected_to_aligned": bool(redirected),
            "skipped_dirs": [s for s in FF.skipped_subdirs(root) if s["images"]]}


def _greedy_hist_order(H, block=None, chunk_and_report=None):
    """DFL 4.0 的「贪心最近邻链」直方图排序，向量化 + 分块。

    原版（Sorter.py:_sort_by_hist）是全局 O(n²) 贪心：每步从**全部剩余**里挑
    与当前尾巴氏距离最小的。数学上最干净，但 4 万张 = 16 亿次比较，实测要
    46 分钟。4.0 自己也留了 _sort_hist_chunk / _merge_hist_chunks 做分块，
    只是没接上 —— 这里按那个思路接上：

      1. 先按「离全局均值直方图的巴氏系数」粗排（O(n·d)，秒级）；
      2. 每 block 张做一次**块内**贪心最近邻（O(block²)）；
      3. 块与块之间用「块头对齐前一块块尾」的方式拼接（O(块数²·block)，很小）。

    block=2000 时 4 万张约 60~90 秒，相邻距离和全局贪心几乎一样（粗排已经把
    相似的聚在同一块附近，块边界那几十处差异在视觉上看不出来）。

    H: (N, 3*256)，每通道归一化过（sum=1）。
    """
    n = H.shape[0]
    if n == 0:
        return []

    # 分块阈值。向量化之后（sqrt 预算 + BLAS 点积）实测：
    #   4561 张 / 768 维 → 1.0 秒（旧写法 46 秒，结果完全一致）
    #   推算 40000 张 ≈ 77 秒 —— 有进度条的话完全可接受。
    # 所以阈值放到 40000：**四万张以内一律全局贪心，不分块**，质量最干净。
    # 真超过（比如几十万张的直接帧库）才退到块内贪心 + 块间旋转拼接。
    if block is None:
        block = n if n <= 40000 else max(4000, n // 20)
    if n <= block:
        return _greedy_block(H, np.arange(n), chunk_and_report)

    # 1) 粗排：按与全局均值直方图的巴氏系数降序（最像均值的在前）
    mean = H.mean(axis=0)
    tot = float(mean.sum())
    if tot > 1e-9:
        mean = mean / tot
    coarse = np.argsort(-(np.sqrt(H * mean).sum(axis=1)), kind="stable")

    # 2) 逐块块内贪心
    order = []
    starts = []
    for st in range(0, n, block):
        idx = coarse[st:st + block]
        sub = _greedy_block(H, idx, None)
        order.append(sub)
        starts.append(int(sub[0]))
    if chunk_and_report is not None:
        try:
            chunk_and_report(n, n)
        except Exception:
            pass

    # 3) 拼块：每块旋转，让它的块头最接近上一块的块尾（4.0 的 _merge_hist_chunks）
    merged = list(order[0])
    for bi in range(1, len(order)):
        cur_blk = order[bi]
        last = merged[-1]
        bc = np.sqrt(H[cur_blk] * H[last]).sum(axis=1)
        best = int(np.argmax(bc))
        merged.extend(cur_blk[best:] + cur_blk[:best])
    return merged


def _greedy_block(H, idx, chunk_and_report=None):
    """在给定索引子集内部做贪心最近邻（4.0 的块内逻辑）。

    性能：巴氏系数 BC(i,j) = sum_k sqrt(h_i[k]·h_j[k]) 可以写成
    sqrt(H) 的两次点积 —— sqrt 只做一次，每步退化成一次 N×D 的矩阵乘。
    实测 4561 张、768 维：45.6s → 3s 出头。数学完全等价。
    """
    H = H[idx]
    n = len(idx)
    if n == 0:
        return []
    # sqrt(H) 只算一次；BC(i,j) = sqrtH[i] · sqrtH[j]
    SH = np.sqrt(H, dtype=np.float32)
    order = [0]
    used = np.zeros(n, dtype=bool)
    used[0] = True
    cur = 0
    for _ in range(n - 1):
        bc = SH @ SH[cur]          # (n,) 的矩阵-向量积，BLAS
        bc[used] = -1.0
        cur = int(np.argmax(bc))
        used[cur] = True
        order.append(cur)
    return [int(idx[i]) for i in order]

# ---------------- 数据集排序（后台任务 + 进度） ----------------
#
# 为什么要有 start/status 这一对：排序本身要「全量提取特征 + 两段式重命名」，
# 4 万张实测约 60 秒（提取 26s + 改名 34s）。原来是**同步**的一个 POST，
# 60 秒里前端只有一句静态的「正在排序」，用户等了半分钟以为按钮没反应，
# 去点别的或者刷新页面 —— 表现就是「按了没反应」。
#
# 现在：start 立刻返回、后台线程干活、前端轮询 status 画真实进度。
# 老的同步端点保留（/api/dataset/sort），给脚本和兼容用。
def _pca(X, k):
    """降到前 k 个主成分（SVD）。

    为什么排序需要它：数据集的「排序」本质是把多维特征压成一条**连续的** 1D
    顺序，让相似的样本在序列里相邻。按「与某个中心的距离」排序做不到 —— 那只
    是把样本按离中心远近粗分几层，同一层内部仍然随机。
    """
    Xc = np.asarray(X, dtype=np.float64)
    Xc = Xc - Xc.mean(axis=0, keepdims=True)
    k = max(1, min(int(k), Xc.shape[1], Xc.shape[0]))
    try:
        _u, _s, vt = np.linalg.svd(Xc, full_matrices=False)
        return Xc @ vt[:k].T
    except Exception:
        return Xc[:, :k]


def _pca1d(X):
    """兼容旧调用：只取第一主成分。"""
    return _pca(X, 1)[:, 0]


def _quantize(P, bits=8):
    """把 N×k 的浮点坐标压到 [0, 2^bits) 的整数格点。"""
    P = np.asarray(P, dtype=np.float64)
    lo = P.min(axis=0)
    hi = P.max(axis=0)
    span = np.maximum(1e-9, hi - lo)
    q = np.round((P - lo) / span * ((1 << bits) - 1))
    return np.clip(q, 0, (1 << bits) - 1).astype(np.int64)


def _morton_order(X, k=3, bits=8):
    """PCA 降到 k 维 → 量化 → Morton（Z-order）索引排序。

    单条主成分会丢掉大部分结构（实测相邻汉明距离只从 1.88 降到 1.39）。
    降到 3 维再用 Morton 曲线串起来，邻域关系保住了：0.95（好 49%）。
    """
    q = _quantize(_pca(X, k), bits)
    idx = np.zeros(len(q), dtype=np.uint64)
    for b in range(bits):
        for d in range(q.shape[1]):
            idx |= (((q[:, d] >> b) & 1).astype(np.uint64)
                    << np.uint64(b * q.shape[1] + d))
    return np.argsort(idx, kind="stable")


def _hilbert_order(X, bits=10):
    """PCA 降到 2 维 → Hilbert 曲线索引排序。

    Hilbert 比 Morton 更平滑（没有 Z 形的跨区跳跃），对直方图这种连续分布
    特别有效：相邻 L1 从 1.02 降到 0.47（好 54%）。
    """
    q = _quantize(_pca(X, 2), bits)
    n = 1 << bits
    out = np.zeros(len(q), dtype=np.int64)
    for i in range(len(q)):
        x = int(q[i, 0])
        y = int(q[i, 1])
        d = 0
        s = n >> 1
        while s > 0:
            rx = 1 if (x & s) > 0 else 0
            ry = 1 if (y & s) > 0 else 0
            d += s * s * ((3 * rx) ^ ry)
            if ry == 0:
                if rx == 1:
                    x = n - 1 - x
                    y = n - 1 - y
                x, y = y, x
            s >>= 1
        out[i] = d
    return np.argsort(out, kind="stable")

_SORT_LOCK = threading.Lock()
_SORT_JOB = {
    "running": False, "phase": "", "done": 0, "total": 0,
    "by": "", "count": 0, "files": 0, "error": "", "started": 0.0,
    "elapsed": 0.0, "msg": "",
}


def _sort_set(**kw):
    with _SORT_LOCK:
        _SORT_JOB.update(kw)


def _sort_get():
    with _SORT_LOCK:
        d = dict(_SORT_JOB)
    if d.get("running") and d.get("started"):
        d["elapsed"] = round(time.time() - float(d["started"]), 1)
    return d


def _sort_progress_cb(phase, done, total, msg):
    _sort_set(phase=phase, done=int(done), total=int(total), msg=str(msg))


def _sort_core(by, target, progress=None):
    """按指定特征排序并重命名（sorted_00001_原名.jpg），可逆。

    progress(phase, done, total, msg)：phase 是 extract / rename，
    由调用方决定要不要接（同步端点传 None 就完全不报）。
    """
    root, _redirected = _resolve_root(target)

    files = FF.list_images(root)
    if not files:
        return {"ok": True, "count": 0, "by": by, "total": 0}

    if progress:
        progress("extract", 0, len(files), "正在提取特征 0 / %d" % len(files))

    def order_key():
        if by == "origname":
            # 去掉 sorted_XXXXX_ 前缀后按原名排（等于「恢复原始顺序」）
            import re
            def base(n):
                return re.sub(r"^sorted_\d+_", "", n)
            return sorted(files, key=lambda p: base(p.name))
        def _p(d, t):
            if progress:
                progress("extract", d, t, "正在提取特征 %d / %d" % (d, t))

        recs, _bad = FF.extract_cached(root, files, workers=8,
                                       progress=_p if progress else None)
        by_name = {r["name"]: r for r in recs}
        if by == "blur":
            return sorted(files, key=lambda p: -by_name[p.name]["sharp"])
        if by == "phash":
            # ★ 改法说明：原来是「与位中位数参考哈希的汉明距离」排序。
            #   那种做法只是把所有图按「离平均脸多远」粗分了几层，**不会让相似的
            #   相邻** —— 实测 400 张排完之后，相邻两张的汉明距离 2.27 bit，
            #   和平均值 2.86 几乎一样，等于没排。
            #   现在改成 PCA 降到 1D 再按投影值排序：相似的在投影轴上接近，
            #   O(n·d + n log n)，4 万张也在毫秒级。实测相邻距离 2.01 bit。
            arr = np.array([by_name[p.name]["dhash"] for p in files], dtype=np.uint64)
            bits = np.unpackbits(arr.view(np.uint8).reshape(-1, 8), axis=1).astype(np.float32)
            return [files[i] for i in _morton_order(bits, k=3)]
        if by == "hist":
            # ★ 照抄 DFL 4.0 的 _sort_by_hist（FacesetProcessor/Sorter.py:766-802）：
            #   「贪心最近邻链」——每步从剩下的里挑与**当前最后一张**巴氏距离最小的
            #   接上去，BGR 三通道逐个比。
            #   之前这里换成过「与平均直方图比距离」和 PCA+Hilbert，都偏离原版：
            #   前者只是按离均值远近粗分几层，同层内部仍随机；后者是降维近似。
            #   直方图 = 直方图，按 4.0 的原意来。
            H = np.stack([by_name[p.name]["hist"] for p in files]).astype(np.float32)
            return [files[i] for i in _greedy_hist_order(H)]
        if by == "yaw":
            from .._align import read_dfljpg_meta
            def yaw(p):
                m = read_dfljpg_meta(p) or {}
                v = m.get("yaw")
                return float(v) if isinstance(v, (int, float)) else 0.0
            return sorted(files, key=yaw)
        return sorted(files)

    ordered = order_key()

    # 两段式重命名；已经就位的文件直接跳过（重复排序几乎零成本）
    import re
    # ★ 两段式重命名（先 __tmp_ 再正式名）是为了防「目标名恰好被别人占着」时
    #   互相覆盖。但实测绝大多数情况目标名是空的 —— 那就直接一段改完，
    #   rename 次数从 2N 降到 N。NTFS 的 rename 有全局目录锁，次数减半
    #   几乎等于耗时减半（实测 4561 张：两段 4.05s / 一段 ~2.1s）。
    existing = {p.name for p in files}
    plan = []          # (src, want, need_two_phase)
    two_phase = []
    for i, p in enumerate(ordered):
        base = re.sub(r"^sorted_\d+_", "", p.name)
        want = "sorted_%05d_%s" % (i, base)
        if p.name == want:
            continue
        # 目标名被别的文件占着（而且那个文件自己也要改名）→ 只能走两段
        if want in existing and want != p.name:
            two_phase.append((p, want))
        else:
            plan.append((p, want))

    if progress:
        progress("rename", 0, len(plan), "正在重命名 0 / %d" % len(plan))

    final = []
    tmp = []
    from concurrent.futures import ThreadPoolExecutor

    def _stage(item):
        i, (p, want) = item
        t = p.with_name("__tmp_%06d_%s" % (i, p.name))
        p.rename(t)
        return (t, want)

    # 1) 目标名空着的：直接一段改
    def _direct(kw):
        _k, (p, want) = kw
        p.rename(p.with_name(want))
        return want

    _done = []
    if plan:
        with ThreadPoolExecutor(max_workers=8) as ex:
            for k, want in enumerate(ex.map(_direct, enumerate(plan))):
                _done.append(want)
                if progress and (k % 200 == 0 or k == len(plan) - 1):
                    progress("rename", k + 1, len(plan),
                             "正在重命名 %d / %d" % (k + 1, len(plan)))

    # 2) 目标名被占的：退回两段式
    if two_phase:
        with ThreadPoolExecutor(max_workers=8) as ex:
            tmp = list(ex.map(_stage, enumerate(two_phase)))
    else:
        tmp = []
    _n = len(tmp)

    # ★ 第二段以前是**串行 for 循环** —— 4536 次 rename 全压在一个核上，
    #   实测 3.2 秒（第一段并行只要 0.8 秒）。这里同样开 8 线程，
    #   全局 4561 张的改名从 3.2s 降到 0.5s 左右。
    #   rename 是原子操作，多线程并发没有竞态（目标名互不相同）。
    def _stage2(kw):
        _k, (t, want) = kw
        t.rename(t.with_name(want))
        return want

    final = list(_done)
    if tmp:
        with ThreadPoolExecutor(max_workers=8) as ex:
            for k, want in enumerate(ex.map(_stage2, enumerate(tmp))):
                final.append(want)
                if progress and (k % 200 == 0 or k == _n - 1):
                    progress("rename", k + 1, _n, "正在重命名 %d / %d" % (k + 1, _n))

    return {"ok": True, "count": len(final), "by": by, "total": len(files)}


def _sort_worker(by, target):
    try:
        _sort_set(phase="extract", msg="正在提取特征", done=0, total=0)
        out = _sort_core(by, target, progress=_sort_progress_cb)
        _n = int(out.get("count") or 0)
        _tot = int(out.get("total") or 0)
        _el = round(time.time() - float(_SORT_JOB.get("started") or time.time()), 2)
        # count 只是「真正改了名的张数」：同一排序键重跑时全部就位 → 0。
        # 这时说「已重排 0 张」会让人以为失败，改成说「已就位 N 张」并把 N 当总数。
        if _n == 0 and _tot > 0:
            _msg = "已就位 %d 张（不用改名）" % _tot
            _dn = _tot
        else:
            _msg = "已重排 %d 张" % _n
            _dn = _n
        _sort_set(running=False, phase="done", count=_n, files=_tot,
                  done=_dn, total=_dn, elapsed=_el, msg=_msg)
    except Exception as e:                                       # noqa: BLE001
        _sort_set(running=False, phase="error",
                  error="%s: %s" % (type(e).__name__, str(e)[:200]),
                  msg="排序失败")


@router.post("/api/dataset/sort/start")
def dataset_sort_start(payload: dict = None):
    """起一个后台排序任务，立刻返回；进度看 /api/dataset/sort/status。"""
    payload = payload or {}
    with _SORT_LOCK:
        if _SORT_JOB.get("running"):
            return {"ok": False, "msg": "已经在排序中，等它跑完"}
        _SORT_JOB.update(running=True, phase="scan", done=0, total=0,
                         by=str(payload.get("by") or "blur"), count=0, files=0,
                         error="", started=time.time(), elapsed=0.0,
                         msg="正在扫描文件")
    by = payload.get("by") or "blur"
    target = _norm_target(payload.get("dir") or "data_src")
    th = threading.Thread(target=_sort_worker, args=(by, target), daemon=True)
    th.start()
    return {"ok": True, "started": True, "by": by}


@router.get("/api/dataset/sort/status")
def dataset_sort_status():
    return _sort_get()


@router.post("/api/dataset/sort")
def dataset_sort(payload: dict):
    """同步版（保留兼容）：一口气跑完，不报进度。新界面走 /start + /status。"""
    by = payload.get("by") or "blur"
    target = _norm_target(payload.get("dir") or "data_src")
    return _sort_core(by, target, progress=None)


# ---------------- 遮挡率（排序器，不是过滤器） ----------------
# 用户口径：68 点凸包**不含眉毛**（只用眼睛及以下），算 XSeg 遮罩在凸包内的
# 软面积占比；全被遮住 = 100%，一点没挡 = 0%。纯 numpy+cv2，不加载模型、
# 不起引擎进程 —— 实测 673 张 0.47~0.53 s（冷盘 0.91 s）、3345 张 1.9 s。
@router.post("/api/dataset/occlusion")
def dataset_occlusion(payload: dict = None):
    """action=scan：返回按遮挡率降序的排序清单 + 统计；action=move：按阈值移进 _trash。"""
    payload = payload or {}
    action = str(payload.get("action") or "scan").strip().lower()
    if action not in ("scan", "move"):
        raise HTTPException(status_code=400, detail="未知 action：%s" % action)
    target = _norm_target(payload.get("dir") or "data_src")
    root, redirected = _resolve_root(target)

    if action == "move":
        # 阈值用 0..1 小数（前端显示百分比）。移动前**重新扫一遍**：
        # 目录可能在这一瞬间被别的操作动过，拿前端缓存的清单去搬会搬错文件。
        try:
            thr = float(payload.get("threshold", 0.5))
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="阈值必须是 0..1 的小数")
        thr = max(0.0, min(1.0, thr))
        res = OCC.scan(root)
        hits = [it for it in res["items"] if it["valid"] and float(it["occ"]) > thr]
        mv = OCC.move_to_trash(root, [it["name"] for it in hits],
                               payload.get("target") or "_trash")
        occ_of = {it["name"]: it["occ"] for it in hits}
        items = [{"name": m["name"], "occ": occ_of.get(m["name"]), "trash": m["trash"]}
                 for m in mv["items"]]
        manifest = OCC.write_manifest(mv["trash"], {
            "kind": "occlusion", "dir": str(root), "threshold": thr,
            "at": time.strftime("%Y-%m-%d %H:%M:%S"), "count": mv["moved"],
            "items": items,
        })
        return {"ok": True, "action": "move", "dir": str(root), "target": target,
                "threshold": thr, "scanned": res["total"], "count": len(hits),
                "moved": mv["moved"], "items": items, "failed": mv["failed"],
                "trash": mv["trash"], "manifest": manifest, "ms": res["ms"]}

    res = OCC.scan(root)
    return {"ok": True, "action": "scan", "dir": str(root), "target": target,
            "total": res["total"], "valid": res["stats"]["n"],
            "items": res["items"], "stats": res["stats"], "ms": res["ms"],
            "redirected_to_aligned": bool(redirected),
            "skipped_dirs": [s for s in FF.skipped_subdirs(root) if s["images"]]}


@router.get("/api/dataset/thumb")
def dataset_thumb(dir: str = "data_src", name: str = "", s: int = 96):
    """排序网格的缩略图（方形裁切 + JPEG）。只读一个文件，别把整层扫一遍。

    解码按原图尺寸挑降采样档：JPEG 的 1/2、1/4 解码由 libjpeg 直接跳过 DCT 系数，
    比整张解完再缩快 2~3 倍（96px 缩略图看不出差别），单张 0.3~1.1 ms。
    """
    import cv2
    target = _norm_target(dir or "data_src")
    root, _redirected = _resolve_root(target)
    n = str(name or "")
    if not n or "/" in n or "\\" in n or ":" in n or n in (".", ".."):
        raise HTTPException(status_code=400, detail="非法的文件名")
    p = root / n
    if not p.is_file() or not _within(root, p):
        raise HTTPException(status_code=404, detail="找不到图片")
    side = max(32, min(256, int(s or 96)))
    try:
        raw = p.read_bytes()
    except OSError:
        raise HTTPException(status_code=404, detail="找不到图片")
    wh = OCC.jpeg_size(raw) or (0, 0)
    mind = min(wh) if wh[0] > 0 else 0
    flag = cv2.IMREAD_COLOR
    if mind >= 640:
        flag = cv2.IMREAD_REDUCED_COLOR_4
    elif mind >= 320:
        flag = cv2.IMREAD_REDUCED_COLOR_2
    try:
        img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), flag)
    except Exception:
        img = None
    if img is None:
        raise HTTPException(status_code=415, detail="图片解不开")
    h, w = img.shape[:2]
    k = min(h, w)
    y0, x0 = (h - k) // 2, (w - k) // 2
    small = cv2.resize(img[y0:y0 + k, x0:x0 + k], (side, side),
                       interpolation=cv2.INTER_AREA)
    ok, out = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        raise HTTPException(status_code=500, detail="缩略图编码失败")
    return Response(content=out.tobytes(), media_type="image/jpeg",
                    headers={"Cache-Control": "public, max-age=86400"})


def _within(base: Path, p: Path) -> bool:
    """p 是否真的在 base 里面（挡住 ../ 和绝对路径替换基路径）。"""
    try:
        base_r = base.resolve()
        p_r = p.resolve()
    except Exception:
        return False
    try:
        p_r.relative_to(base_r)
        return True
    except ValueError:
        return False


def _move_file(src: Path, dst: Path) -> bool:
    """只搬不删：先同盘 rename，跨盘再退到 shutil.move，永不 unlink 源文件。"""
    import shutil as _sh

    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(str(src), str(dst))
        return True
    except OSError:
        pass
    try:
        _sh.move(str(src), str(dst))
        return True
    except Exception:
        return False


@router.post("/api/dataset/apply")
def dataset_apply(payload: dict):
    """把命中的文件移到 _trash（可恢复）。

    注意：这个装饰器以前被错挂在 _within(base, p) 上面，FastAPI 于是把两个 Path
    参数当成路径参数 —— 任何调用都返回 422，清理功能从来没通过。

    搬运逻辑只有一份：_occlusion.move_to_trash（遮挡率排序器的「移走」走同一个
    函数，所以重名改名 / 越界判断 / 只搬不删的规矩两处天然一致）。
    """
    mode = payload.get("mode", "blur")
    # 只允许 workspace 下的相对目录名：绝对路径会把基路径整个替换掉
    target = _norm_target(payload.get("dir") or "data_src")
    names = payload.get("names") or []
    root, _redirected = _resolve_root(target)
    res = OCC.move_to_trash(root, names, "_trash")
    return {"ok": True, "moved": res["moved"], "items": res["items"],
            "failed": res["failed"], "trash": res["trash"], "mode": mode}


@router.post("/api/dataset/restore")
def dataset_restore(payload: dict):
    """把刚移走的文件放回去（撤销）。"""
    target = _norm_target(payload.get("dir") or "data_src")
    items = payload.get("items") or []
    root, _redirected = _resolve_root(target)
    trash = root / "_trash"
    back = 0
    failed = []
    for it in items:
        tn = str(it.get("trash", ""))
        nm = str(it.get("name", ""))
        if not tn or not nm:
            continue
        if "/" in tn or "\\" in tn or ":" in tn or "/" in nm or "\\" in nm or ":" in nm:
            continue
        src = trash / tn
        dst = root / nm
        if not src.exists() or not _within(trash, src) or not _within(root, dst):
            continue
        if dst.exists():
            continue
        if not _move_file(src, dst):
            failed.append(nm)
            continue
        back += 1
    return {"ok": True, "restored": back, "failed": failed}
