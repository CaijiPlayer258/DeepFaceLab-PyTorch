"""性别分类（InsightFace genderage.onnx）—— 给合成器 / 人脸库的一个弱标签。

只做「男 / 女」（+ 置信度）：不猜年龄、不猜种族。

- 模型：weights/genderage.onnx（1.3 MB，见 weights/manifest.json 的 legacy 组）。
- 输入：对齐后的人脸图（BGR，任意尺寸）→ resize 96×96 → RGB → **0..255 原值**。
  模型图开头自带 Sub(127.5) / Mul(1/128)，别再归一化一遍 —— 归一化两遍会把
  logits 压成 ±0.1，基本等于瞎猜（实测：双重归一化 84/84 全判女、置信度≈0.55；
  正确取值后 mean|logit diff| 3.5，性别分布正常）。
- 输出：[gender_logits ×2, age/100]：argmax(前两维)，0=女、1=男
  （insightface model_zoo/attribute.py 的 Attribute 就是这么读的）。
- 只跑 CPU（96×96 小模型 ~1ms/张），不占 GPU；进程内只加载一次。
  模型缺失 / 加载失败 → predict() 返回 None，调用方当「不知道」，不报错。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

_SESS = {"m": None, "tried": False}


def model_path():
    """genderage.onnx 在哪：weights_dir() → 仓库 weights/ → workspace/modelhub。"""
    bases = []
    try:
        from ._paths import weights_dir
        bases.append(Path(weights_dir()))
    except Exception:
        pass
    try:
        from ._common.paths import ROOT, WORKSPACE
        bases.append(Path(ROOT) / "weights")
        bases.append(Path(WORKSPACE) / "modelhub")
    except Exception:
        pass
    for base in bases:
        cand = base / "genderage.onnx"
        if cand.is_file():
            return cand
    return None


def _session():
    if _SESS["tried"]:
        return _SESS["m"]
    _SESS["tried"] = True
    try:
        p = model_path()
        if p is None:
            return None
        sess = None
        # 编译过的 TRT 引擎优先（引擎页可以编译 genderage）。这里是多线程调用（每个请求
        # 一个线程）：use_graph=False + own_stream=True —— CUDA Graph 是在「捕获它的那个
        # 线程」的流上建的，跨线程 replay 会把整个进程打崩（上代 2D106 踩过）。
        try:
            from .backend_models.engines import try_engine
            from ._common.paths import WORKSPACE
            sess = try_engine(str(WORKSPACE), "genderage", str(p),
                              use_graph=False, own_stream=True)
        except Exception:
            sess = None
        if sess is None:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.log_severity_level = 3
            sess = ort.InferenceSession(str(p), sess_options=so,
                                        providers=["CPUExecutionProvider"])
        _SESS["m"] = sess
    except Exception:
        _SESS["m"] = None
    return _SESS["m"]


def available() -> bool:
    return _session() is not None


def predict(face_bgr):
    """人脸图（BGR，对齐过最好）→ {"gender": "male"|"female", "score": 0..1} 或 None。"""
    sess = _session()
    if sess is None:
        return None
    try:
        import cv2
        img = np.asarray(face_bgr)
        if img.ndim != 3 or img.shape[2] < 3 or img.shape[0] < 8 or img.shape[1] < 8:
            return None
        x = cv2.resize(img[:, :, :3], (96, 96), interpolation=cv2.INTER_LINEAR)
        if x.dtype != np.uint8 and float(np.max(x)) <= 1.5:
            x = x * 255.0                              # 0..1 的浮点图也算原值
        x = x[:, :, ::-1].astype(np.float32)           # BGR → RGB
        blob = np.ascontiguousarray(x.transpose(2, 0, 1))[None]
        o = np.asarray(sess.run(None, {sess.get_inputs()[0].name: blob})[0][0]).reshape(-1)
        if o.size < 2:
            return None
        g = int(np.argmax(o[:2]))
        e = np.exp(o[:2] - float(o[:2].max()))
        p = float(e[g] / e.sum())
        return {"gender": "male" if g == 1 else "female", "score": round(p, 4)}
    except Exception:
        return None
