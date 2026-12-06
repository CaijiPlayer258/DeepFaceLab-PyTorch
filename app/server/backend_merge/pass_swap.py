# -*- coding: utf-8 -*-
"""Pass k：只装一个模型，跑它名下的脸，把「脸原料」按 chunk 落盘（docs/37 第 2 步）。

产物（默认 <视频>_cache/pool/）：
    pass_<model>.json     脸清单：{frame, idx, chunk, key, size, box, model}
    chunks/<model>_0000.npz  相邻 chunk_frames 帧的原料合批，键 = "f<frame>_<idx>"
        每键两个数组：pred (S,S,3 u8) · prd_dfm (S,S u8)

为什么一趟只装一个模型：两个 1.5GB 的 dfm 会话在 8GB 卡上会互相把对方挤进换页，
实测 warm 阶段直接卡住（线程栈见 workspace/*.stacks.txt）。一趟一模型，显存就只有一份。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np


def _pool_dir(video: Path) -> Path:
    d = video.parent / (video.stem + "_cache") / "pool"
    d.mkdir(parents=True, exist_ok=True)
    return d


def run(video, index_path, model_name, dfm_path, chunk_frames=16,
        limit=None, log=print, out_dir=None, want_xseg=False, on_face=None,
        on_stage=None, face_type="whole_face", settings=None) -> dict:
    """跑一趟：只处理 index.json 里属于 model_name 的脸。

    返回 {model, faces, chunks, size, elapsed_s, path}。
    """
    import cv2
    from .pipeline_stages import _dfm_session, _dfm_run_batch, _dfm_release
    from facelib.LandmarksProcessor import get_transform_mat
    from facelib.FaceType import FaceType

    video = Path(str(video))
    log("[pass] enter model=%s want_xseg=%s limit=%s" % (model_name, want_xseg, limit))
    def _stage(what):
        try:
            if on_stage:
                on_stage(what)
        except Exception:                                     # noqa: BLE001
            pass
    _stage("load")
    idx = json.loads(Path(str(index_path)).read_text(encoding="utf-8", errors="replace"))
    mine = [f for f in (idx.get("faces") or []) if str(f.get("model") or "") == str(model_name)]
    if limit:
        mine = mine[:int(limit)]
    if not mine:
        log("[pass:%s] 这张表里没有属于它的脸" % model_name)
        return {"model": model_name, "faces": 0, "chunks": 0, "size": 0, "elapsed_s": 0.0,
                "path": ""}

    # 上一趟的 dfm 会话先放掉：8 GB 卡上两份会话叠着，第二趟装载会慢到分钟级
    try:
        _n_gone = _dfm_release(keep=str(dfm_path))
        if _n_gone:
            log("[pass:%s] 已释放上一趟的 dfm 会话 %d 份" % (model_name, _n_gone))
    except Exception as _e:                                # noqa: BLE001
        log("[pass:%s] 释放上一趟会话失败（%r），继续" % (model_name, _e))
    ent = _dfm_session(str(dfm_path))
    _stage("run")
    size = int(ent[2])
    # XSeg：mask_mode 走遮罩网络时必须有它，否则合成用的遮罩口径和导出不一致
    # （实测：只有 dfm 遮罩时，合成结果与快速导出差 34 LSB，差异全在脸框内）。
    _xseg = None
    _mask_src = ""
    if want_xseg:
        try:
            from .pipeline_stages import _mask_src as _msfn
            # ★ _mask_src 返回的是 **dict**（{source, model, label, ...}），不是字符串。
            #   以前这里 str(...) 之后传给 _stage_xseg，norm_model("<dict repr>") 认不出
            #   → 回落 lite→xseg 的顺序 → **永远加载 XSegLite**，用户选 XSeg 也没用。
            #   而下面那句「遮罩来源与导出一致」是照着这个假的 label 打的。
            # 兜底：settings 是关键字参数，调用方没给时是 None（不是未定义）——
            # 但只要有人少传一个位置参数就可能变成 NameError，所以显式取。
            _ms = _msfn(locals().get("settings") or {})   # 界面选的遮罩来源（XSegLite / XSeg / DFM）
            _mask_src = str((_ms or {}).get("model") or "")
        except Exception as _e:                                # noqa: BLE001
            from .loud import note as _ln
            _ln("pass_swap 取遮罩来源", _e, "遮罩来源按空处理（可能少一张遮罩）", log)
            _mask_src = ""
        try:
            from .pipeline_stages import _stage_xseg
            _xseg, _xs_res = _stage_xseg(str(_mask_src or ""))
            log("[pass:%s] 已装载 XSeg（遮罩来源与导出一致）" % model_name)
        except Exception as _e:                                # noqa: BLE001
            log("[pass:%s] XSeg 装载失败（%s: %s），这一趟只有 dfm 遮罩"
                % (model_name, _e.__class__.__name__, str(_e)[:120]))
    t0 = time.time()
    d = Path(str(out_dir)) if out_dir else _pool_dir(video)
    (d / "chunks").mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError("打不开视频：%s" % video)
    cur = -1
    buf, buf_from, buf_key = {}, None, 0
    chunks, done = [], 0
    by_frame = {}
    for f in mine:
        by_frame.setdefault(int(f["frame"]), []).append(f)

    def _flush():
        nonlocal buf, chunks
        if not buf:
            return
        name = "chunks/%s_%04d.npz" % (model_name, len(chunks))
        np.savez_compressed(str(d / name), **buf)
        chunks.append(name)
        buf = {}

    for frame in sorted(by_frame):
        while cur < frame:                                   # 顺序读，不逐帧 seek
            ok = cap.grab()
            if not ok:
                break
            cur += 1
        ok, img = cap.retrieve()
        if not ok or img is None:
            continue
        faces = by_frame[frame]
        if on_face and faces:
            try:
                on_face(len(faces))
            except Exception:                                  # noqa: BLE001
                pass
        ins, mats = [], []
        for f in faces:
            try:
                x, y, w, h = [float(v) for v in (f.get("box") or ())]
            except Exception:                                # noqa: BLE001
                continue
            # ★ index.json 里有 kps68 就直接用（Pass 0 用 with_kps=True 算好存进去的）。
            #   每张脸算一次 68 点约 350ms，而分趟导出是**每个模型各读一遍同一张表** ——
            #   3 个模型就是同一张脸算 3 遍，白白多花 2/3 的时间。
            #   没有 kps68（老项目的旧 index.json、或别的调用方）才回退去算。
            _k68 = f.get("kps68")
            if _k68:
                try:
                    lm = np.asarray(_k68, np.float32)
                    if lm.shape != (68, 2):
                        lm = None
                except Exception:                          # noqa: BLE001
                    lm = None
            else:
                lm = None
            if lm is None:
                from .compose import _frame_landmarks
                # _frame_landmarks 要的是 {box:[x1,y1,x2,y2]}；index 里存的是 [x,y,w,h]
                det = {"box": [x, y, x + w, y + h], "kps": f.get("kps5") or []}
                lm = _frame_landmarks(img, det, [x, y, x + w, y + h])
            if lm is None:
                continue
            # 和预览同一个口径：界面选了 full_face / head 就得按它取景，否则同一张脸
            # 喂给 dfm 的构图和预览不同，贴回去五官大小/朝向会差一截。
            _ft = {"half_face": FaceType.HALF, "midfull_face": FaceType.MID_FULL,
                   "full_face": FaceType.FULL, "whole_face": FaceType.WHOLE_FACE,
                   "head": FaceType.HEAD}.get(str(face_type or "").strip().lower(),
                                              FaceType.WHOLE_FACE)
            mat = get_transform_mat(np.asarray(lm, np.float32), size, _ft, scale=1.0)
            warped = cv2.warpAffine(img, mat, (size, size), flags=cv2.INTER_CUBIC)
            ins.append(np.clip(warped.astype(np.float32) / 255.0, 0, 1))
            # ★ 每张脸自己的裁剪必须跟着它一起存。以前是 `warped_u8 = warped` 覆盖同一个
            #   变量，然后第二个循环里 `mask_batch([pred, warped_u8])` 拿到的永远是**最后一张
            #   脸**的图 —— 同一帧 2 张脸以上时，第 0..n-2 张脸的 xseg-dst 遮罩是用别人的剪影
            #   算出来的。默认 mask_mode=8（xseg_prd × xseg_dst）就中，表现是脸被切掉一块
            #   或者贴进一块不该贴的肤色；单脸帧完全正常 —— 正好是「预览对、导出一部分帧不对」。
            mats.append((f, mat, lm, warped))
        if not ins:
            continue
        outs = _dfm_run_batch(ent, np.stack(ins, axis=0), want_u8=True)
        for (f, _mat, lm, _warped_u8), got in zip(mats, outs):
            try:
                pred, prd, _dst = got[0], got[1], (got[2] if len(got) > 2 else None)
            except Exception:                                # noqa: BLE001
                continue
            p = np.asarray(pred)
            if p.dtype != np.uint8:
                p = np.clip(p * 255.0, 0, 255).astype(np.uint8)
            # prd 可能是 None：_dfm_run_batch 在输出路数 < 3 时会明确返回 None
            # （pipeline_stages.py:1372-1375）。以前只判了 _dst，没判 prd ——
            # np.asarray(None) * 255.0 直接 TypeError，整趟导出崩在这里。
            if prd is None:
                from .loud import note as _ln2
                _ln2("pass_swap 取 dfm 的 prd 遮罩", RuntimeError("这个模型没有 prd 输出"),
                     "这张脸只按 dfm 的 pred 贴，遮罩按全 1 处理", log)
                m = np.full((p.shape[0], p.shape[1]), 255, np.uint8)
            else:
                m = np.asarray(prd)
                if m.dtype != np.uint8:
                    m = np.clip(m * 255.0, 0, 255).astype(np.uint8)
                if m.ndim == 3:
                    m = m[:, :, 0]
            key = "f%06d_%d" % (int(f["frame"]), int(f["idx"]))
            if buf_from is None:
                buf_from = int(f["frame"])
            buf[key + "_lm"] = np.asarray(lm, np.float32)
            if _xseg is not None:
                try:
                    _ms = _xseg.mask_batch([np.asarray(p, np.float32) / 255.0,
                                            np.clip(_warped_u8.astype(np.float32) / 255.0, 0, 1)],
                                           out_size=256) or []
                    if len(_ms) >= 2:
                        buf[key + "_xprd"] = np.asarray(_ms[0], np.float32) * 255.0
                        buf[key + "_xdst"] = np.asarray(_ms[1], np.float32) * 255.0
                except Exception as _e:                        # noqa: BLE001
                    from .loud import note as _ln
                    _ln("pass_swap 算 XSeg 遮罩", _e, "这张脸只有 dfm 遮罩，合成口径会和导出一致性变差", log)
            buf[key + "_pred"] = p
            buf[key + "_mask"] = m
            # DFM 的第三路输出是 dst 遮罩（模型自带的）。以前 `_dst` 解出来就扔了 ——
            # 后果是 merge_final 只能给合成传 dst_dfm=None，于是 mask_mode=3（dst）、
            # 4（prd×dst）、5（prd+dst）、9 这几档在导出侧退化：3 直接掉进
            # compose._prepare_mask 的 `wrk is None → np.ones`，整块 S×S 方框贴回原帧。
            # 六阶段那条路一直是存 `_dstdm` 的（pipeline_stages 里读 <key>_dstdm.png），
            # 这里对齐。
            if _dst is not None:
                _d8 = np.asarray(_dst)
                if _d8.dtype != np.uint8:
                    _d8 = np.clip(_d8 * 255.0, 0, 255).astype(np.uint8)
                if _d8.ndim == 3:
                    _d8 = _d8[:, :, 0]
                buf[key + "_dstdm"] = _d8
            done += 1
        if buf_from is not None and (frame - buf_from) >= int(chunk_frames):
            _flush()
            buf_from = None
    _flush()
    cap.release()

    meta = {"model": str(model_name), "dfm": str(dfm_path), "size": int(size),
            "faces": int(done), "chunks": list(chunks),
            "elapsed_s": round(time.time() - t0, 1)}
    p = d / ("pass_%s.json" % model_name)
    p.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8", errors="replace")
    log("[pass:%s] %d 张脸 · %d 个 chunk · %d px · %.1fs · %s"
        % (model_name, done, len(chunks), size, meta["elapsed_s"], p))
    meta["path"] = str(p)
    return meta
