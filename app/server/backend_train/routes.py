# -*- coding: utf-8 -*-
"""训练控制（从 app.py 按路径前缀抽出）。"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import subprocess as _sp
import threading
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import FileResponse, StreamingResponse

from .. import app as _app_mod
from . import events as _load_events
from .._paths import engine_python as _engine_python
from .. import _train_device as _tdev
from .._common.paths import WORKSPACE
from ..app import (WEBUI_PORT, _DFL_ROOT, _engine_supports_cpu_only, _gpu_list, _kill_train_tree, _last_preview_state, _model_dat, _repair_option_strings, _sweep_orphan_trainers, _train_job, _train_job_lock, _train_worker, _webui_post)

router = APIRouter()


def _warn_payload(job):
    """把加载失败事件整理成界面要的形状（每条带一句可直接显示的 text）。

    训练没在跑就直接给空：横幅是"本次训练的状态"，跟着训练进程一起结束。
    """
    if not job.get("running"):
        return []
    return _load_events.warnings_payload(job.get("warnings") or [])


def _check_target(body):
    """控制类接口（暂停/继续/保存/停止）都作用于"正在训练的那个模型"。
    界面可能切到了别的模型再点暂停 —— 以前会不声不响停掉另一个，现在明确拒绝。"""
    name = str((body or {}).get("name") or "").strip()
    if not name:
        return
    with _train_job_lock:
        cur = _train_job.get("name")
        running = bool(_train_job.get("running"))
    if running and cur and name != cur:
        raise HTTPException(409, "现在训练的是 %s，不是 %s" % (cur, name))

def _mark_stopping(name=None):
    """主动停止前先打标记 —— worker 靠它区分「用户停」和「崩了」。

    psutil.kill() 在 Windows 上把进程退出码设成 15（SIGTERM），
    而 worker 的收尾只看 _train_job['stopping']：没这个标记，「点了停止」
    就会被渲染成「训练失败 · 训练进程退出码 15」。
    """
    try:
        from .._common import runctl as _rc
        with _rc._train_job_lock:
            _rc._train_job["stopping"] = True
            _rc._train_job["ok"] = True          # 主动停止不算失败
    except Exception:
        pass


@router.post("/api/train/start")
def train_start(body: dict):
    body = body or {}
    name = str(body.get("name") or "").strip()
    if not name:
        raise HTTPException(400, "缺少模型名")
    dat = _model_dat(name)
    if dat is None:
        raise HTTPException(404, "找不到模型 %s —— 先用「新建模型」建一个，或检查 workspace/model 里有没有 %s_SAEHD_data.dat" % (name, name))
    if not (_engine_python()).is_file():
        raise HTTPException(500, "找不到 4.0 的引擎（%s）—— 见 app/server/_paths.py：可以写 engine.txt 或设 DFL_ENGINE_ROOT" % _DFL_ROOT)
    # ★ 锁内**立即抢占** running，而不是等 _train_worker 跑起来再设。
    #
    #   以前只在锁里读一下 running，真正的 running=True 在 runctl._train_worker
    #   第 613 行 —— 而 worker 之前还有 200 多行（读 dat、选设备、写 options、
    #   _probe_dataset 扫目录、释放显存会话），实测窗口 2~8 秒。
    #   这期间任何重复的 POST /api/train/start 都能通过检查，各自起一个训练进程：
    #   用户连点两下 = 两个进程，每个再起 32 个 SampleLoader 预取进程，
    #   内存直接爆（日志里那个 MemoryError 就是这么来的）。
    #   「没连点也会启动多个」就是窗口期内前端任何一次重试/重渲染触发的结果。
    #
    #   抢占之后所有失败路径都要把它放回去，否则界面会永远卡在「训练中」。
    with _train_job_lock:
        if _train_job["running"]:
            raise HTTPException(409, "已经在训练 " + _train_job["name"])
        _train_job["running"] = True
        _train_job["name"] = name
        _train_job["stopping"] = False
    _thread_started = False
    try:
        # 可选 options：一次请求就把"参数 + 启动"做完（前端不必先 POST /config 再 start）
        opts_in = body.get("options")
        if isinstance(opts_in, dict) and opts_in:
            from ..routes_models import _clean_options
            import pickle as _pk
            try:
                _data = _pk.loads(dat.read_bytes())
                _cur = _data.get("options") or {}
                _clean, _bad = _clean_options(opts_in, _cur)
                if _bad:
                    raise HTTPException(400, "这些参数类型不对: " + ", ".join(_bad))
                _cur.update(_clean)
                _data["options"] = _cur
                _tmp = dat.with_suffix(".dat.tmp")
                _tmp.write_bytes(_pk.dumps(_data))
                try:
                    from ..backend_models.routes import _replace_retry as _rep
                    _rep(_tmp, dat)
                except ImportError:
                    _tmp.replace(dat)
                try:
                    from ..backend_models.routes import _write_opt_cache as _woc
                    _woc(dat, _data.get("iter") or 0, _data.get("options") or {})
                except Exception:
                    pass
            except HTTPException:
                raise
            except Exception as _e:
                raise HTTPException(500, "写入训练参数失败: " + str(_e)[:120])
        fixed = _repair_option_strings(name)
        if fixed:
            print("[trainer] 修好了参数里的说明文字: " + ", ".join(fixed), flush=True)

        # ── 设备：参数已落盘，这里先按 dat 里的 device 验一遍 ──
        # 放在起线程之前，非法值才能变成一条能读懂的 400（带上可用 GPU 列表）；
        # 否则错误只会留在后台线程里，前端拿到的仍是 {"ok": true}，用户以为开训了。
        dev_raw, plan, dev_err = None, None, None
        try:
            import pickle as _pk2
            dev_raw = (_pk2.loads(dat.read_bytes()).get("options") or {}).get("device")
        except Exception:
            dev_raw = None
        try:
            plan = _tdev.plan(dev_raw, _gpu_list(), _engine_supports_cpu_only())
        except _tdev.DeviceOptionError as _e:
            dev_err = str(_e)
        if dev_err:
            raise HTTPException(400, dev_err)

        # ── 训练数据前置检查 ──
        #
        # 放在起线程之前，理由和上面的设备校验完全一样：非法状态要变成一条
        # 能读懂的 400，而不是让后台线程报错、前端拿到 {"ok": true}。
        #
        # 为什么这条非做不可：4.0 在 data_src / data_dst 没有对齐脸时会抛
        # ValueError 但**不退出**，继续等 —— 界面就一直停在「加载模型…已等 N 分钟」。
        # runctl.py 里有一条靠匹配 stdout 文案的兜底，但它要等进程真的起来、
        # 加载完权重、初始化完 CUDA 才生效（几十秒），而且前端并没有读那个 fatal 字段。
        # 在这里先摸一遍目录，几百微秒就能给出确定答案。
        # ★ 必须用模型里实际存的 options.src / options.dst / options.pretrain，
        #   不能硬编码 workspace/data_src/aligned。
        #
        #   踩过的坑：这里原来写死 `WORKSPACE/'data_src'/'aligned'`，用户在界面上
        #   把 src 指到别的目录（比如复用一个已经有对齐脸的目录）时会误报
        #   「data_src/aligned — 目录里没有图片」—— 查的根本不是用户填的那个路径。
        #   预训练模式更离谱：pretrain=True 时引擎只用 options.pretrain 那份数据，
        #   src/dst 根本不读，却还在那儿校验 src/dst。
        def _resolve_user_path(raw, fallback_sub):
            """把 dat 里的路径变成绝对路径。相对路径按 WORKSPACE 或仓库根解析。"""
            s = str(raw or "").strip()
            if not s:
                return WORKSPACE / fallback_sub / "aligned"
            s = s.replace("\\", "/")
            p0 = Path(s)
            if p0.is_absolute():
                return p0
            # 相对路径：先按 WORKSPACE（界面上的默认值就是 workspace\data_src\aligned），
            # 再按仓库根（老 dat 里存过 'app/data/...' 这种）
            for base in (WORKSPACE, WORKSPACE.parent):
                cand = base / s
                if cand.is_dir():
                    return cand
            return WORKSPACE / s

        def _probe_dataset(d):
            if not d.is_dir():
                return "目录不存在：" + str(d)
            pak = d / "faceset.pak"
            try:
                if pak.is_file() and pak.stat().st_size > 0:
                    return None          # pak 模式：有打包好的 faceset 就算有数据
            except Exception:
                pass
            try:
                for _p in d.iterdir():
                    if _p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                        return None      # 有一张就够，不用扫全目录
            except Exception as _e:
                return "目录读不了：" + str(_e)[:80]
            return "目录里没有图片"

        # 读模型 dat 里的 options —— 和 _train_worker 用的是同一份文件（_model_dat 负责
        # 按模型名找到 <name>_<archi>_data.dat，_read_dat 负责 pickle 并做 4.0→4.1 的迁移）。
        _opts = {}
        try:
            from .._common.model_info import _model_dat as _mdat, _read_dat as _rdat
            _dp = _mdat(str(name))
            if _dp is not None:
                _opts = dict((_rdat(_dp) or {}).get("options") or {})
        except Exception:
            _opts = {}

        _is_pretrain = bool(_opts.get("pretrain", False))
        _bad_ds = []
        if _is_pretrain:
            # 预训练只用 options.pretrain_dataset_path 那一份数据，src/dst 不参与。
            # key 名以 ModelBase.py:1603 的标签表为准（'pretrain_dataset_path': '预训练集'）。
            # 没填的话退回 src 目录 —— 引擎侧同样把空串当「用 src」。
            _pd = _resolve_user_path(_opts.get("pretrain_dataset_path") or _opts.get("src"), "data_src")
            _why = _probe_dataset(_pd)
            if _why:
                _bad_ds.append("预训练集（%s）— %s" % (_pd, _why))
        else:
            for _key, _label in (("src", "src 人脸集"), ("dst", "dst 人脸集")):
                _pd = _resolve_user_path(_opts.get(_key), "data_%s" % _key)
                _why = _probe_dataset(_pd)
                if _why:
                    _bad_ds.append("%s（%s）— %s" % (_label, _pd, _why))
        if _bad_ds:
            raise HTTPException(400,
                                "训练数据是空的，没有启动训练：\n"
                                + "\n".join("  · " + x for x in _bad_ds)
                                + "\n\n1) 先跑「提取器」把素材对齐（分辨率要和模型一致）"
                                "\n2) 或者换一个已经有对齐脸的模型（分辨率必须一致，不做自动缩放）")

        # 训练要独占显存：先把合成器/预览 worker 常驻的 dfm / XSeg 会话放掉，
        # 否则「没在跑合成，却提示显存不足」或训练峰值被挤爆。
        try:
            from ..backend_merge import vram as _vram
            _r1 = _vram._vram_release_inproc("训练启动")
            # ★ 用 _vram_reclaim 而不是 _free_preview_sessions：后者只让 worker unload，
            #   而 WDDM 上「卸了模型」不等于还给驱动（进程还握着 CUDA context/arena，
            #   实测卸掉 1 份模型后 nvidia-smi free 只涨 ~0.1GB）。_vram_reclaim 会在
            #   腾不够时把 worker 进程整个回收掉，训练前那一档显存才真的空出来。
            _r2 = _vram._vram_reclaim("训练启动")
            print("[trainer] 释放合成会话: %s / %s · 腾出 %.0f MB"
                  % (_r1.get("why") or _r1.get("freed"), _r2.get("did"),
                     float(_r2.get("freed_mb") or 0.0)), flush=True)
        except Exception as _e:
            print("[trainer] 释放合成会话失败（忽略）: %s" % str(_e)[:120], flush=True)

        threading.Thread(target=_train_worker, args=(name, bool(body.get("cpu_only"))), daemon=True).start()
        _thread_started = True
    finally:
        # 抢占了 running 却没成功起线程（校验失败 / 写 options 炸了 / 释显存抛了），
        # 必须放回去，否则界面永远卡在「训练中」，用户再也开不了训练。
        if not _thread_started:
            with _train_job_lock:
                _train_job["running"] = False
    return {"ok": True, "name": name, "running": True,
            "device": plan, "device_banner": plan["banner"]}


@router.post("/api/train/save")
def train_save(body: dict = None):
    _check_target(body)
    """立即保存：让 4.0 在下一个迭代结束后落盘（不打断训练）。"""
    with _train_job_lock:
        if not _train_job["running"]:
            raise HTTPException(409, "现在没有在训练")
        _train_job["saving"] = True
        _train_job["saving_until"] = time.time() + 20
    try:
        _webui_post("/request-save")
    except Exception as e:
        with _train_job_lock:
            _train_job["saving"] = False
        raise HTTPException(503, "训练还没加载完（WebUI 未就绪）：%s" % str(e)[:120])
    return {"ok": True, "msg": "已请求保存，下一个迭代后落盘"}


@router.post("/api/train/pause")
def train_pause(body: dict = None):
    _check_target(body)
    """暂停：挂起训练进程（psutil suspend），迭代停在原地，显存不释放。"""
    with _train_job_lock:
        if not _train_job["running"]:
            raise HTTPException(409, "现在没有在训练")
        if _train_job["paused"]:
            return {"ok": True, "paused": True}
    proc = _app_mod._train_proc
    if proc is None or proc.poll() is not None:
        raise HTTPException(409, "训练进程不在")
    try:
        import psutil
        p = psutil.Process(proc.pid)
        p.suspend()
        for c in p.children(recursive=True):
            try:
                c.suspend()
            except Exception:
                pass
    except Exception as e:
        raise HTTPException(500, "挂起失败：%s" % str(e)[:120])
    with _train_job_lock:
        _train_job["paused"] = True
    return {"ok": True, "paused": True}


@router.post("/api/train/resume")
def train_resume(body: dict = None):
    _check_target(body)
    with _train_job_lock:
        if not _train_job["running"]:
            raise HTTPException(409, "现在没有在训练")
        if not _train_job["paused"]:
            return {"ok": True, "paused": False}
    proc = _app_mod._train_proc
    if proc is None or proc.poll() is not None:
        raise HTTPException(409, "训练进程不在")
    try:
        import psutil
        p = psutil.Process(proc.pid)
        for c in p.children(recursive=True):
            try:
                c.resume()
            except Exception:
                pass
        p.resume()
    except Exception as e:
        raise HTTPException(500, "恢复失败：%s" % str(e)[:120])
    with _train_job_lock:
        _train_job["paused"] = False
    return {"ok": True, "paused": False}


@router.post("/api/train/stop")
def train_stop(body: dict = None):
    _check_target(body)
    """停止：先请 4.0 保存并退出（/request-quit），超时再强杀整棵树。"""
    with _train_job_lock:
        running = _train_job["running"]
        _train_job["stopping"] = True
    if not running:
        n = _sweep_orphan_trainers("(停止时发现遗留)")
        return {"ok": True, "msg": ("已清理 %d 个遗留训练进程" % n) if n else "没有在训练"}
    # 挂起状态下整个进程（包括 WebUI 线程）都冻着，先恢复再发指令 ——
    # 否则每一次 /request-quit 都会超时，白等 90 秒最后强杀。
    with _train_job_lock:
        paused = _train_job["paused"]
    if paused:
        try:
            import psutil
            if _app_mod._train_proc:
                p_ = psutil.Process(_app_mod._train_proc.pid)
                for c_ in p_.children(recursive=True):
                    try:
                        c_.resume()
                    except Exception:
                        pass
                p_.resume()
        except Exception:
            pass
        with _train_job_lock:
            _train_job["paused"] = False
        time.sleep(0.5)

    graceful = False
    for attempt in range(6):
        try:
            _webui_post("/request-quit", timeout=2.0)
            graceful = True
            break
        except Exception:
            # 前两次就够判断它是不是还在加载模型：加载期 WebUI 端口没起，
            # 以前会连等 6×4 秒再等 90 秒，用户感受就是点了停止没反应。
            if attempt >= 1:
                if _app_mod._train_proc is not None and _app_mod._train_proc.poll() is None:
                    time.sleep(2.0)
                    # 先打标记再杀：worker 的收尾逻辑靠 _train_job["stopping"] 判断
                    # 「是用户停的还是崩的」。少了这一步，主动停止会被显示成
                    # 「训练失败 · 训练进程退出码 15」（psutil.kill = SIGTERM = 15）。
                    _mark_stopping()
                    _kill_train_tree()
                    return {"ok": True, "graceful": False,
                            "msg": "训练还在加载模型（未进入迭代），已直接结束"}
                break
            time.sleep(1.0)

    # 等它自己收尾（保存 + 退出）。
    # 实测：5 个权重文件落盘约 5 秒；引擎侧现在保存完直接 _exit，收尾几乎是瞬时的。
    # 90 秒太长 —— 真卡住时用户要干等一分半，这里收到 30 秒（仍是保存耗时的 6 倍余量）。
    for _ in range(30):
        if _app_mod._train_proc is None or _app_mod._train_proc.poll() is not None:
            break
        time.sleep(1)
    if _app_mod._train_proc is not None and _app_mod._train_proc.poll() is None:
        _mark_stopping()
        _kill_train_tree()
        return {"ok": True, "graceful": False, "msg": "已强制结束（没等到它自己退出）"}
    return {"ok": True, "graceful": graceful,
            "msg": "已保存并退出" if graceful else "已结束"}


@router.get("/api/train/preview")
def train_preview(wait: float = 0.0):
    """把 4.0 WebUI 的实时预览转出来。

    训练进程会在 127.0.0.1:6790 起一个监控服务：
      GET /request-preview  → 让它下一轮吐一张
      GET /preview          → pop 语义，取走就没了

    wait=N 会**一直等到有新图**（最多 N 秒）再返回。前端点「刷新」时用它，
    否则拿到的是上一次的缓存 —— 看起来就是「点了没反应 / 有滞后」。

    返回体在最外层补三个字段（4.0 原样透传 previews/labels）：
      fresh  这次是不是真的拿到了新图
      iter   这张图对应的迭代数（拿到新图时记录）
      age_s  这张图距今多少秒
    """
    import json as _json
    import time as _time
    import urllib.request

    port = WEBUI_PORT
    base = "http://127.0.0.1:%d" % port
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _get(path, timeout=1.2):
        req = urllib.request.Request(base + path, headers={"User-Agent": "dfl41"})
        with opener.open(req, timeout=timeout) as r:
            return r.read()

    def _pack(raw, fresh):
        try:
            d = _json.loads(raw)
        except Exception:
            d = {"previews": [], "labels": {}}
        d["fresh"] = bool(fresh)
        d["iter"] = int(_last_preview_state.get("iter") or 0)
        at = float(_last_preview_state.get("at") or 0)
        d["age_s"] = round(time.time() - at, 1) if at else None
        return Response(content=_json.dumps(d).encode("utf-8"),
                        media_type="application/json",
                        headers={"Cache-Control": "no-store"})

    _wait_s = max(0.0, min(float(wait or 0.0), 25.0))
    deadline = time.time() + _wait_s
    requested = False
    raw = None

    # ★ 只有调用方明确要「新图」（wait > 0）时才去 POST /request-preview。
    #
    # 以前是无条件 POST：哪怕只是带 wait=0 来读缓存，也会让训练进程多做一次
    # 完整前向（send_preview → onGetPreview → encoder+inter+双解码器），
    # 416/bs2 实测让那一步多花 98 ms，256/ae320 多花 161 ms。
    # 而前端进训练页会自动拉一次、失败还每 6 秒重试最多 15 次 ——
    # 每次重试都在白跑一次前向。
    _want_new = _wait_s > 0.0

    while True:
        if not requested and _want_new:
            try:
                # ★ 必须 POST + 密码：引擎侧 train_control.py 的 /request-preview
                #   只写在 do_POST 里，GET 走的是「unknown path」404。
                #   以前这里用 _get()，于是每一次都在 404 上被下面的 except 吞掉、
                #   立刻返回空 previews —— 训练跑得好好的（iter 在涨），界面却永远
                #   停在「还没有预览图」。4.0 的 WebUI 用的也是 POST。
                _webui_post("/request-preview", timeout=0.8)
                requested = True
            except Exception:
                # 请求没送达（引擎刚起 / 一时不应答）也别立刻认输：队列里可能已经
                # 排着一张 —— /preview 是 pop 语义，取走就没了，先试一次再决定返回空。
                try:
                    _d = _json.loads(_get("/preview", timeout=1.2))
                    if _d.get("previews"):
                        _raw = _json.dumps(_d).encode("utf-8")
                        _last_preview_state.update({"body": _raw,
                                                    "iter": _train_job.get("iter") or 0,
                                                    "at": time.time()})
                        return _pack(_raw, True)
                except Exception:
                    pass
                # 训练没在跑（或还没起 WebUI）：别让前端干等
                cached = _last_preview_state.get("body")
                if cached:
                    return _pack(cached, False)
                return _pack(b'{"previews":[],"labels":{}}', False)
        try:
            d = _json.loads(_get("/preview"))
            if d.get("previews"):
                raw = _json.dumps(d).encode("utf-8")
                _last_preview_state.update({"body": raw,
                                            "iter": _train_job.get("iter") or 0,
                                            "at": time.time()})
                return _pack(raw, True)
        except Exception:
            pass
        if time.time() >= deadline:
            break
        _time.sleep(0.2)

    cached = _last_preview_state.get("body")
    if cached:
        return _pack(cached, False)
    return _pack(b'{"previews":[],"labels":{}}', False)




def _last_notice(lines):
    """从引擎日志里取最后一条 [notice] 提示（常驻信息条用）。"""
    for line in reversed(list(lines or [])):
        text = str(line or "").strip()
        if text.startswith("[notice]"):
            return text[len("[notice]"):].strip()
    return None
@router.get("/api/train/status")
def train_status():
    """训练状态。

    warnings[] 是**模块加载失败**的结构化事件（引擎打 [DFL-LOAD-EVENT] 行，
    app._train_worker 收进 _train_job）。它刻意做成状态而不是一次性通知：
    训练还在跑的时候，前端每次轮询 / 刷新页面 / 重进训练页都能再拿到一遍，
    于是那条"某模块被重置"的常驻横幅会重新出现 —— 这正是想要的行为，
    因为模型现在确实是从那个模块的初始状态在训练。
    """
    with _train_job_lock:
        j = _train_job
        it = int(j.get("iter") or 0)
        rate = float(j.get("it_s") or 0.0)
        started = float(j.get("started_at") or 0.0)
        target = int(j.get("target") or 0)
        elapsed = (time.time() - started) if (started and j["running"]) else 0.0
        eta = None
        if target and rate > 0 and it < target:
            eta = int((target - it) / rate)
        # 「启动了很久但一条迭代都没出来」= 卡在加载阶段。引擎那边的 Trainer 主线程
        # 卡在 e.wait()（无 timeout），trainerThread 出错时只打 Error: + traceback 就
        # break，往 c2s 塞的 close 没有人读 —— 于是进程一直活着、一条 [#iter] 都不打。
        # 以前界面就停在「加载模型…已等 17m43s」，用户以为在加载，其实是死了。
        stalled = False
        stall_hint = None
        if j["running"] and not j.get("iter_seen"):
            tail = "\n".join((j.get("log") or [])[-25:])
            _low = tail.lower()
            # ★ 分两档判定：
            #   · **可以立刻确定**的问题（找不到对齐脸 / 没有训练数据 / 显存不足 /
            #     引擎抛异常）—— 引擎日志里已经写明了，不用再等 2 分钟。
            #     以前一律等 120 秒，于是用户盯着「加载模型…已等 27s」，
            #     而日志里早就写着「请检查 dst 人脸集路径」，只是没升上来。
            #   · **说不出理由的卡住** —— 才等满 120 秒。
            _known = None
            if "请检查 dst" in tail or "请检查 src" in tail:
                _known = "找不到对齐脸：" + tail.split("请检查")[-1].strip().split("\n")[0][:70]
            elif "no training data" in _low or "训练数据是空的" in tail:
                _known = "训练数据是空的：src / dst 里没有当前分辨率的对齐脸"
            elif "out of memory" in _low or "cublas_status_alloc_failed" in _low:
                _known = "显存不足（见下面的 CUDA 提示）"
            elif "Traceback" in tail or "Error:" in tail:
                _known = "引擎抛了异常但没有退出（日志里有 Traceback）"
            if _known:
                stalled = True
                stall_hint = _known
            elif elapsed >= 120:
                stalled = True
                stall_hint = "2 分钟没有一条迭代，引擎多半死在初始化（看日志尾巴）"
        return {"running": j["running"], "name": j["name"],
                "iter": it, "ok": j["ok"],
                "stalled": stalled, "stall_hint": stall_hint,
                "error": j["error"], "log": j["log"][-80:],
                # 引擎打 [notice] 前缀的常驻提示（预训练 inter 重置等），
                # 前端用它渲染一条蓝色信息条；没有就是 None。
                "notice": _last_notice(j["log"]),
                "it_s": rate, "elapsed_s": int(elapsed),
                "target_iter": target, "eta_s": eta,
                "iter_seen": bool(j.get("iter_seen")),
                "paused": bool(j.get("paused")),
                "saving": bool(j.get("saving")) and time.time() < float(j.get("saving_until") or 0),
                "stopping": bool(j.get("stopping")),
                "last_backup_iter": j.get("last_backup_iter") or 0,
                "lr": j.get("lr") or 0.0,
                "loss_src": j.get("loss_src"),
                "loss_dst": j.get("loss_dst"),
                "history": j.get("history") or [],
                "warnings": _warn_payload(j),
                "has_preview": bool(_last_preview_state.get("body")),
                "preview_iter": _last_preview_state.get("iter") or 0,
                # 设备回显：device=<值> → CUDA_VISIBLE_DEVICES=<env> 由 _train_worker
                # 算好存在 _train_job 里。老前端不读这个字段也不受影响。
                "device": j.get("device")}


@router.get("/api/devices")
def api_devices():
    """可用训练设备：GPU 的真实名字 + 显存。

    界面上的"设备"下拉以前只有 0 / 1 / 0,1 这种序号 —— 用户得自己开命令行
    跑 nvidia-smi 才知道 0 是哪张卡。这里直接把型号返给前端。
    """
    gpus = []
    try:
        import subprocess as _sp
        r = _sp.run(["nvidia-smi", "--query-gpu=index,name,memory.total",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=6,
                    creationflags=getattr(_sp, "CREATE_NO_WINDOW", 0))
        for line in (r.stdout or "").strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 3 and parts[0].isdigit():
                gpus.append({"idx": int(parts[0]), "name": parts[1],
                             "mem_mb": int(float(parts[2])) if parts[2].replace(".", "").isdigit() else 0})
    except Exception:
        pass
    cpu = os.environ.get("PROCESSOR_IDENTIFIER") or "CPU"
    try:
        cpu = (os.cpu_count() or 0) and ("CPU (%d 线程)" % (os.cpu_count() or 0)) or "CPU"
    except Exception:
        pass
    return {"gpus": gpus, "cpu": cpu}


# ============================================================
# 训练预览右键菜单 → 数据集文件操作（打开文件夹 / 排除 / 恢复）
# ============================================================
def _pv_ds_dir(name, side):
    """按模型 dat 的 options.src / options.dst 解析数据集目录。"""
    if side not in ("src", "dst"):
        raise HTTPException(400, "side 只能是 src / dst")
    if not name:
        with _train_job_lock:
            name = str(_train_job.get("name") or "")
    dat = _model_dat(name) if name else None
    if dat is None:
        raise HTTPException(404, "找不到模型 " + str(name or "?"))
    import pickle as _pk
    try:
        opts = _pk.loads(dat.read_bytes()).get("options") or {}
    except Exception:
        opts = {}
    raw = str(opts.get(side) or "").strip() or ("data_%s/aligned" % side)
    p = Path(raw.replace("\\", "/"))
    if not p.is_absolute():
        for base in (WORKSPACE, WORKSPACE.parent):
            cand = base / p
            if cand.is_dir():
                return cand
        p = WORKSPACE / p
    return p


def _pv_safe_name(file):
    """只要纯文件名（防止 ../ 穿越）。"""
    f = str(file or "").strip()
    if (not f or "/" in f or "\\" in f or ":" in f or f in (".", "..")
            or "\x00" in f):
        raise HTTPException(400, "文件名不合法")
    return f


@router.post("/api/train/preview/reveal")
def preview_reveal(body: dict):
    """右键菜单点文件名：在资源管理器里打开所在文件夹并选中该文件。"""
    body = body or {}
    name = str(body.get("name") or "").strip()
    side = str(body.get("side") or "").strip()
    file = _pv_safe_name(body.get("file"))
    d = _pv_ds_dir(name, side)
    cand = [d / file, d / "_excluded" / file]
    target = next((p for p in cand if p.exists()), None)
    if target is None:
        raise HTTPException(404, "找不到文件：%s" % file)
    try:
        import sys as _sys
        flags = getattr(_app_mod, "_NO_WINDOW", 0)
        if _sys.platform.startswith("win"):
            _sp.Popen(["explorer", "/select," + str(target)], creationflags=flags)
        elif _sys.platform == "darwin":
            _sp.Popen(["open", "-R", str(target)])
        else:
            _sp.Popen(["xdg-open", str(target.parent)])
    except Exception as e:                                  # noqa: BLE001
        raise HTTPException(500, "打不开所在目录：%s" % str(e)[:160])
    return {"ok": True, "path": str(target)}


@router.post("/api/train/preview/exclude")
def preview_exclude(body: dict):
    """把预览里的数据集图片排除：移进 <数据集>/_excluded/。

    只挪文件不删除（可以「恢复此图」）。正在跑的训练不用停：
    SampleLoaderV4 读不到文件会自动跳过（_load_one_process 返回 None → 剔除）。
    """
    body = body or {}
    name = str(body.get("name") or "").strip()
    side = str(body.get("side") or "").strip()
    file = _pv_safe_name(body.get("file"))
    d = _pv_ds_dir(name, side)
    src_p = d / file
    dst_dir = d / "_excluded"
    dst_p = dst_dir / file
    if not src_p.exists():
        if dst_p.exists():
            return {"ok": True, "file": file, "side": side, "already": True}
        raise HTTPException(404, "找不到文件：%s" % file)
    try:
        dst_dir.mkdir(parents=True, exist_ok=True)
        if dst_p.exists():
            dst_p = dst_dir / (Path(file).stem + "." + str(int(time.time())) + Path(file).suffix)
        try:
            os.replace(str(src_p), str(dst_p))
        except OSError:
            import shutil
            shutil.move(str(src_p), str(dst_p))
    except Exception as e:                                  # noqa: BLE001
        raise HTTPException(500, "排除失败：%s" % str(e)[:160])
    return {"ok": True, "file": file, "side": side, "moved_to": str(dst_p)}


@router.post("/api/train/preview/restore")
def preview_restore(body: dict):
    """恢复被排除的图：把 _excluded/ 里的文件挪回数据集目录。"""
    body = body or {}
    name = str(body.get("name") or "").strip()
    side = str(body.get("side") or "").strip()
    file = _pv_safe_name(body.get("file"))
    d = _pv_ds_dir(name, side)
    src_p = d / "_excluded" / file
    dst_p = d / file
    if not src_p.exists():
        if dst_p.exists():
            return {"ok": True, "file": file, "side": side, "already": True}
        raise HTTPException(404, "找不到被排除的文件：%s" % file)
    try:
        if dst_p.exists():
            raise HTTPException(409, "数据集里已经有同名文件：%s" % file)
        try:
            os.replace(str(src_p), str(dst_p))
        except OSError:
            import shutil
            shutil.move(str(src_p), str(dst_p))
    except HTTPException:
        raise
    except Exception as e:                                  # noqa: BLE001
        raise HTTPException(500, "恢复失败：%s" % str(e)[:160])
    return {"ok": True, "file": file, "side": side}
