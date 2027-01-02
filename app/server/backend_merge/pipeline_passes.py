# -*- coding: utf-8 -*-
"""多模型导出走分趟（docs/37）：Pass0 扫描 → 每个模型一趟 → 闸门 → 合流 → 编码。

为什么单独一条路：旧路径让每个 dfm 各持一份会话（每 lane 再乘一份），8GB 卡上 warm 会卡死。
分趟是「一趟只装一个模型」，显存与模型数解耦。

**跑哪些模型以分配表为准**（index.json 里实际出现的 model），不是 body.models：
库判定可能把脸分给 body 里没有的模型；按 body 循环会漏跑，报「没有任何模型产出脸原料」。
"""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
import tempfile
import time
from pathlib import Path


def _abs_dfm(x, log=print) -> str:
    """库里的 dfm 字段存的是**名字**（阿証…-416），不是路径 —— 直接丢给 _dfm_session
    会 NO_SUCHFILE。这里解析成 workspace/model/<name>[.dfm]，并返回 "" 表示找不到。"""
    p = Path(str(x or "").strip())
    if p.is_file():
        return str(p)
    try:
        from .._common.paths import WORKSPACE
        for c in (Path(str(WORKSPACE)) / "model" / p.name,
                  Path(str(WORKSPACE)) / "model" / (p.name + ".dfm")):
            if c.is_file():
                return str(c)
    except Exception as e:                                     # noqa: BLE001
        from .loud import note
        note("passes 解析 dfm 路径", e, "库里的模型名无法变成路径", log)
    return ""


def run(cfg, log=print, progress=None, cancelled=None) -> dict:
    """跑完整一单。cfg: video / out / models / config / start / end / crf / encoder。"""
    from .merge_final import merge
    from .pass0 import scan
    from .pass_swap import run as pass_run
    from .meter import _STAGE_METER as _METER
    from .loud import note, need
    from .. import _merge_runner as MR

    t0 = time.time()
    video = Path(str(cfg["video"]))
    out = Path(str(cfg["out"]))
    crf = int(cfg.get("crf") or 17)
    need(cfg, ["video", "out", "config"], "passes.run")

    # 上一单（失败/取消）留下的池先清掉：这一单会重新 scan 从头算，分趟不支持续跑。
    # 旧 chunk 按 `<模型名>_NNNN` 覆写，换过模型 / 上一单 chunk 更多时就会一直留着 → 越攒越大。
    try:
        _stale_pool = video.parent / (video.stem + "_cache") / "pool"
        if _stale_pool.is_dir():
            shutil.rmtree(str(_stale_pool), ignore_errors=True)
    except Exception:
        pass

    enc = str(cfg.get("encoder") or "").strip()
    if "nvenc" in enc:
        preset = "p5"
    elif enc.startswith("libx"):
        preset = "medium"
    else:
        enc, preset = "libx264", "medium"

    def _p(pct, msg, done=None, total=None, meta=None):
        _hb['t'] = time.time()
        if progress:
            progress(int(pct), msg, done, total, meta or {})
        log(msg)

    models = [m for m in (cfg.get("single_models") or []) if m.get("dfm") or m.get("name")]
    if not models:
        raise RuntimeError("passes: cfg.single_models 为空（这一单没有模型）")

    # ---- 看门狗：45 s 没有任何进度就把所有线程栈写到 <out>.stacks.txt ----
    # 为什么要它：分趟走 HTTP worker 线程时，第 2 趟会停在「装载模型 …」不动，
    # 而同一份代码在主线程里 2 s 就跑完 —— 没有栈就只能猜。
    _hb = {'t': time.time(), 'done': False}
    _stack_path = Path(str(cfg.get('out') or 'passes_out')).with_suffix('.stacks.txt')
    def _watchdog():
        import faulthandler
        dumped = 0.0
        while not _hb['done']:
            time.sleep(2)
            idle = time.time() - _hb['t']
            if idle >= 45 and (time.time() - dumped) >= 30:
                dumped = time.time()
                try:
                    with open(str(_stack_path), 'a', encoding='utf-8', errors="replace") as fh:
                        fh.write('\n==== %s · 空闲 %.0fs ====\n' % (time.strftime('%H:%M:%S'), idle))
                        faulthandler.dump_traceback(file=fh)
                    log('[watchdog] %.0fs 没进度，线程栈已写入 %s' % (idle, _stack_path.name))
                except Exception:                              # noqa: BLE001
                    pass
    threading.Thread(target=_watchdog, daemon=True, name='passes-watchdog').start()
    # ① 扫描
    _mm = int((cfg.get("config") or {}).get("mask_mode", 6) or 0)
    _mask_on = _mm >= 6                     # 6/7/8/9 才走遮罩网络；<6 用 dfm 遮罩
    _n_lane = max(1, min(8, int((cfg.get('config') or {}).get('compose_lanes') or 8)))
    _e_lane = max(1, min(6, int((cfg.get('config') or {}).get('encode_lanes') or 3)))
    try:
        _METER.begin()
        _METER.reset(lanes={
            'frames': ['解码'],
            'det': ['TinyMog#0'],
            'dfm': [str((models[0] or {}).get('name') or 'dfm') + '#0'] if models else ['dfm#0'],
            'xseg': ['XSegLite#0'],
            'compose': ['t%d' % i for i in range(_n_lane)],
            'encode': ['e%d' % i for i in range(_e_lane)],
        })
    except Exception:                                   # noqa: BLE001
        pass
    _p(2, "分趟导出：扫描人脸分配表 …",
       meta={"phase": "scan", "pass_i": 0, "pass_n": len(models), "pool": 0,
             "mask_on": bool(_mask_on), "frozen": False})
    _scan_t = {"n": 0, "last": 0.0}
    def _scan_frame(nb):
        try:
            _METER.tick("frames")
            if nb:
                _METER.tick("det", nb)
        except Exception:                                     # noqa: BLE001
            pass
        # 扫描心跳：以前这里只 tick 计数器、不调 _p → updated_at 一直停在起单那一刻：
        #   · 10 分钟后 _merge_job_stale() 误判「僵尸」→ 允许再起一单，两个 scan 同时
        #     tick 同一个单例 meter → 「切帧」计数翻倍（7.45 万 → 14 万）；
        #   · 界面 pct 卡在 2%，像卡死。每秒一报 + 刷新心跳。
        try:
            _scan_t["n"] += 1
            _hb["t"] = time.time()
            if time.time() - _scan_t["last"] >= 1.0:
                _scan_t["last"] = time.time()
                _p(2, "分趟导出：扫描人脸分配表 %d 帧 …" % _scan_t["n"],
                   meta={"phase": "scan", "pass_i": 0, "pass_n": len(models),
                         "pool": 0, "mask_on": bool(_mask_on), "frozen": False})
        except Exception:                                     # noqa: BLE001
            pass

    # ★ cfg["start"] 的契约是**1 起**（pipeline_stages.py 里明写「start_frame 从 1 数起」，
    #   前端也是 frameFrom > 0 才发），而 scan() 的 start 是 **0 起下标**。
    #   以前直接原样传，于是区间首帧（0 起 S-1）被跳过 —— 只丢 1 帧，不致命，
    #   但既然对账就一并对齐。end 不用动：0 起开区间 [S, E) 的末帧正是 1 起闭区间的 E。
    _start0 = max(0, int(cfg.get("start") or 0) - 1)
    # ★ with_kps=True：68 点每张脸约 350ms（pass0.py:147 自己写的），而分趟导出
    #   会让**每个模型各算一遍同一张脸**（3 个模型 = 算 3 遍）。在 Pass 0 算一次
    #   存进 index.json，后面每趟直接读，省掉 (N-1) 倍。这是「分趟导出慢一个量级」
    #   的主因之一，和正确性无关但用户感知最强。
    idx = scan(video, models=models, plan_payload=cfg.get("plan_payload"),
               start=_start0,
               end=(int(cfg["end"]) if cfg.get("end") else None), log=log,
               with_kps=True,
               on_frame=_scan_frame,
               cancelled=(cancelled or None))
    if cancelled and cancelled():
        raise RuntimeError("已取消")
    total_faces = int(idx.get("swap_faces") or 0)
    if not total_faces:
        raise RuntimeError("这一单没有任何待换的脸（检测 %d 张，一张都没分配到模型）"
                           % int(idx.get("detected") or 0))

    # ② 按分配表决定跑哪些模型
    by_name = {str(m.get("name") or ""): _abs_dfm(m.get("dfm"), log) for m in models}
    try:
        from .. import _faces as _store
        from .compose import _auto_library
        lib = _auto_library({"project": cfg.get("project")})
        if lib is not None:
            for g in (_store.load_index(lib).get("groups") or []):
                nm = str(g.get("name") or "")
                if nm and not by_name.get(nm):
                    by_name[nm] = _abs_dfm(g.get("dfm"), log)
    except Exception as e:                                     # noqa: BLE001
        note("passes 读人脸库", e, "跨组判定不可用，只能用 body.models 里的模型", log)

    need_names = []
    for f in (idx.get("faces") or []):
        nm = str(f.get("model") or "")
        if nm and nm not in need_names:
            need_names.append(nm)
    todo = [{"name": n, "dfm": by_name.get(n, ""), "faces": []} for n in need_names]
    missing = [m["name"] for m in todo if not m["dfm"]]
    if missing:
        note("passes 模型解析", RuntimeError("%s" % missing),
             "这些模型的名字在 workspace/model 下找不到 .dfm，会被跳过", log)
    todo = [m for m in todo if m["dfm"]]
    if not todo:
        raise RuntimeError("分配表里的模型都找不到对应的 .dfm（表里：%s）" % (need_names or "空"))

    # ③ 逐趟
    metas = []
    done_faces = 0
    pool_idx = video.parent / (video.stem + "_cache") / "pool" / "index.json"
    for k, m in enumerate(todo, start=1):
        if cancelled and cancelled():
            raise RuntimeError("已取消")
        nm = str(m.get("name") or "")
        _p(2 + int(40 * (k - 1) / max(1, len(todo))),
           "分趟导出：第 %d/%d 趟 · %s" % (k, len(todo), nm),
           meta={"phase": "pass", "pass_i": k, "pass_n": len(todo),
                 "pass_label": nm, "faces_done": done_faces,
                 "faces_total": total_faces, "pool": done_faces,
                 "mask_on": bool(_mask_on), "frozen": True})
        try:
            _METER.force_lanes({"dfm": [str(nm) + "#0"]})   # 这一趟的模型名，图上要跟着换
        except Exception:                                     # noqa: BLE001
            pass
        _live = {"faces": 0}

        def _on_face(n, _nm=nm):
            try:
                _METER.tick("dfm", n)
                if _mask_on:
                    _METER.tick("xseg", n)
                _METER.note_batch({"dfm": n})
                _live["faces"] += int(n)
                if _live["faces"] % 8 == 0:          # 池子边跑边长，别等整趟结束
                    _p(2 + int(40 * (k - 1) / max(1, len(todo))),
                       "分趟导出：第 %d/%d 趟 · %s" % (k, len(todo), _nm),
                       meta={"phase": "pass", "pass_i": k, "pass_n": len(todo),
                             "pass_label": _nm, "faces_done": done_faces + _live["faces"],
                             "faces_total": total_faces,
                             "pool": done_faces + _live["faces"],
                             "mask_on": bool(_mask_on), "frozen": True})
            except Exception:                                 # noqa: BLE001
                pass

        def _on_stage(what, _k=k, _nm=nm):
            try:
                _p(2 + int(40 * (_k - 1) / max(1, len(todo))),
                   ("分趟导出：第 %d/%d 趟 · %s · %s"
                    % (_k, len(todo), _nm, "装载模型 …" if what == "load" else "推理中")),
                   meta={"phase": "load" if what == "load" else "pass",
                         "pass_i": _k, "pass_n": len(todo), "pass_label": _nm,
                         "faces_done": done_faces, "faces_total": total_faces,
                         "pool": done_faces, "mask_on": bool(_mask_on), "frozen": True})
            except Exception:                                 # noqa: BLE001
                pass

        r = pass_run(video, pool_idx, nm, str(m["dfm"]), log=log, on_stage=_on_stage,
                     want_xseg=True, on_face=_on_face,
                     face_type=str((cfg.get("config") or {}).get("face_type") or "whole_face"),
                     # settings 要一起传：pass_swap 里的 _mask_src 靠它决定加载
                     # XSegLite 还是 XSeg。不传就是空 dict → _mask_src 按 mask_mode
                     # 推断成 XSegLite（用户选了 XSeg 也不生效）。
                     settings=cfg.get("settings"))
        done_faces += int(r.get("faces") or 0)
        if r.get("faces"):
            metas.append(r["path"])
    if not metas:
        raise RuntimeError("没有任何模型产出脸原料")

    # ④ 闸门后的合流 —— 逐帧合成后直接灌给 ffmpeg（rawvideo stdin），**不落 PNG 临时文件**
    # 以前：merge() 先把全部帧写成 %TEMP%\dfl_passes_*/%08d.png，再让 ffmpeg 读序列编码。
    # 1080p 一张 PNG ~2~3MB → 1.65 万帧 ≈ 40~60GB；C 盘只剩几个 GB 时就会在 mux 阶段
    # 报「[out#0/mp4] Error muxing a packet … -28 (No space left on device)」。
    # 现在和快速导出一致：rawvideo 直通 stdin，中间一张图都不落盘。
    _p(45, "分趟导出：闸门打开，合流+编码（每帧只混合一次）…",
       meta={"phase": "merge", "pass_i": len(todo), "pass_n": len(todo),
             "pool": done_faces, "faces_total": total_faces,
             "mask_on": bool(_mask_on), "frozen": True})
    _end0 = (int(cfg["end"]) if cfg.get("end") else None)
    _tot = int(idx.get("frames") or 0)
    _exp_n = max(1, (int(_end0) if _end0 else _tot) - _start0)
    import subprocess as sp
    import cv2
    try:
        _ff = MR._resolve_ffmpeg("", "", Path("."))
        ffmpeg = str(_ff[0] if isinstance(_ff, (tuple, list)) else _ff)
    except Exception as e:                                     # noqa: BLE001
        note("passes 找 ffmpeg", e, "无法编码，这一单会失败", log)
        raise
    # 源片宽高 / fps（merge 里用的是同一组 cv2 值）
    _cap0 = cv2.VideoCapture(str(video))
    _w0 = int(_cap0.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    _h0 = int(_cap0.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(_cap0.get(cv2.CAP_PROP_FPS) or 25.0)
    _cap0.release()
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
    except Exception as _e:                                     # noqa: BLE001
        note("passes 建输出目录", _e, "编码可能失败", log)
    part = Path(str(out)).with_suffix(".part.mp4")
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-nostats",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "%dx%d" % (_w0, _h0),
           "-framerate", "%.6g" % fps, "-i", "-"]
    if _start0:
        # 音频要跟视频段对齐：-ss 放在 -i 之前是输入 seek（关键帧对齐，够用；精确 seek
        # 会重编码，这里必须 copy 所以只能这样）。
        cmd += ["-ss", "%.6f" % (float(_start0) / fps)]
    cmd += ["-i", str(video), "-map", "0:v:0", "-map", "1:a:0?",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", enc, "-crf", str(int(crf)), "-preset", preset,
            "-pix_fmt", "yuv420p", "-c:a", "copy",
            # 音频必须跟着截断，否则声音从 seek 点一直拷到源片结尾。
            "-t", "%.6f" % (max(1, _exp_n) / max(1e-6, fps)),
            "-progress", "pipe:1", "-nostats", str(part)]
    errfh = tempfile.NamedTemporaryFile(delete=False, suffix=".ffmpeg.log")
    err_path = errfh.name
    errfh.close()
    pr = None
    errfp = None
    _enc_done = 0
    _enc_n = {"n": 0}
    try:
        errfp = open(err_path, "wb")
        pr = sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE, stderr=errfp)

        def _enc_reader():
            _f = pr.stdout
            if _f is None:
                return
            try:
                for _raw in iter(_f.readline, b""):
                    _s = _raw.decode("utf-8", "replace").strip()
                    if not _s.startswith("frame="):
                        continue
                    try:
                        _n = int(_s.split("=", 1)[1])
                    except Exception:                         # noqa: BLE001
                        continue
                    _step = _n - _enc_n["n"]
                    if _step > 0:
                        _enc_n["n"] = _n
                        try:
                            _METER.tick("encode", _step)
                        except Exception:                     # noqa: BLE001
                            pass
                        try:
                            _p(92 + int(7 * min(1.0, _n / max(1, _exp_n))),
                               "分趟导出：编码 %d/%d 帧" % (_n, _exp_n), _n, _exp_n,
                               meta={"phase": "encode", "mask_on": bool(_mask_on)})
                        except Exception:                     # noqa: BLE001
                            pass
            except Exception:                                 # noqa: BLE001
                pass

        _th = threading.Thread(target=_enc_reader, daemon=True, name="passes-enc-prog")
        _th.start()

        def _on_merged(n):
            try:
                _METER.tick("compose")
            except Exception:                                 # noqa: BLE001
                pass
            _p(45 + int(45 * min(1.0, n / max(1, _exp_n))),
               "分趟导出：合流+编码 %d/%d 帧" % (n, _exp_n))

        def _sink(buf):
            try:
                pr.stdin.write(buf.tobytes())
            except (BrokenPipeError, OSError, ValueError) as _e:
                raise RuntimeError("编码进程提前退出（ffmpeg stdin）：%s" % _e)

        # 区间必须一起传下去：以前只给了 scan()，merge() 从第 0 帧写照整片 ——
        # 「选 100~200 帧导出」静默变成全长。
        try:
            res = merge(video, metas, cfg=dict(cfg.get("config") or {}), out_path=str(out),
                        sink=_sink, on_frame=_on_merged, log=log, start=_start0, end=_end0)
        finally:
            try:
                pr.stdin.close()
            except Exception:                                 # noqa: BLE001
                pass
        _th.join(timeout=10)
        _rc = pr.wait()
        _enc_done = _enc_n["n"]
        try:
            errfp.close()
        except Exception:                                     # noqa: BLE001
            pass
        try:
            with open(err_path, "rb") as _ef:
                err_tail = _ef.read()[-2000:].decode("utf-8", "ignore").strip()
        except OSError:
            err_tail = ""
        if _rc:
            raise RuntimeError("编码失败（ffmpeg %s）：%s" % (_rc, err_tail))
        # 编码成功才改名：半截的 .part 留给排障，不要覆盖掉上一次的好成片。
        try:
            os.replace(str(part), str(out))
        except Exception as _e:                                # noqa: BLE001
            note("passes 把 .part 改名成成片", _e,
                 "成片还在 %s 这个临时名上" % part, log)
            raise
    finally:
        try:
            if pr is not None and pr.poll() is None:
                pr.kill()
        except Exception:                                      # noqa: BLE001
            pass
        try:
            if errfp is not None and not errfp.closed:
                errfp.close()
        except Exception:                                      # noqa: BLE001
            pass
        try:
            os.unlink(err_path)
        except OSError:
            pass

    try:
        _METER.tick("encode", max(0, int(res.get("frames") or 1) - int(_enc_done or 0)))
        _METER.stop()
    except Exception:                                     # noqa: BLE001
        pass

    # 分趟的池（<视频>_cache/pool：index.json + chunks/*.npz）是一次性的：
    # 导出成功就删 —— 以前全链路没有一处清它，一个 3 小时片子的池子能留 20 GB。
    # 失败/取消是 raise 走的，到不了这里（保留给下一次重新 scan 前自己清）。
    try:
        _pool_clean = video.parent / (video.stem + "_cache") / "pool"
        if _pool_clean.is_dir():
            shutil.rmtree(str(_pool_clean), ignore_errors=True)
            log("分趟导出：已清理人脸暂存池 %s" % _pool_clean)
        _cache_clean = video.parent / (video.stem + "_cache")
        try:
            if _cache_clean.is_dir() and not any(_cache_clean.iterdir()):
                _cache_clean.rmdir()
        except OSError:
            pass
    except Exception:
        pass

    _hb['done'] = True
    _p(100, "分趟导出完成：%d 帧" % int(res.get("frames") or 0))
    return {"out": str(out), "frames": int(res.get("frames") or 0),
            "faces": int(done_faces), "elapsed_s": round(time.time() - t0, 1)}
