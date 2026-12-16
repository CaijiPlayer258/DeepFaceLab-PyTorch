"""HRFFA（High-Angle Robust Fast Face Alignment）68 点关键点模型。

替代 InsightFace 2D106：对外接口保持一致（landmarks68 / landmarks68_batch，返回
输入图像素坐标的 68 点），调用方（align_stream / stage_faces / pipeline_fused /
compose）不用改裁剪逻辑。

来源：github.com/PINTO0309/High-Angle_Robust_Fast_FaceAlignment（ONNX，动态 batch）。
  · 输入：方形裁剪图（整头或宽松粗裁都行）→ resize 256×256 → BGR→RGB
          → (x/255 − 0.5)/0.5 → NCHW [N,3,256,256]
  · 输出：points [N,68,2]（相对裁剪的 0..1，框外也给坐标）
          vis_logits [N,68,3]（0 图外 / 1 遮挡 / 2 可见）
  · 精度：本机 TRT fp16 vs ORT fp32 点数差 0.35 px（256 画幅）
  · 速度：TRT fp16 batch8 0.32 ms/张（vitt-256）

环境变量 DFL_LANDMARKS=106 可切回 2D106（对照 / 出事故时用）。
"""
from __future__ import annotations

import os

import numpy as np

SIDE = 256
MODEL_FILE = "hrffa_vitt_ibug68_256.onnx"
ENGINE_NAME = "hrffa68"


def use_hrffa() -> bool:
    """默认用 HRFFA；DFL_LANDMARKS=106 时切回 2D106。"""
    v = (os.environ.get("DFL_LANDMARKS") or "hrffa").strip().lower()
    return v not in ("106", "2d106", "insightface", "0", "off", "false", "no")


class HRFFA68:
    """HRFFA 68 点模型；接口对齐 InsightFace106（landmarks68 / landmarks68_batch）。"""

    source = "hrffa"

    def __init__(self, model_path, providers=None, workspace=None, engine_name=None):
        import onnxruntime as ort
        self.sess = None
        if workspace is not None:
            try:
                from ._engines import try_engine
                self.sess = try_engine(workspace, engine_name or ENGINE_NAME, model_path)
            except Exception:
                self.sess = None
        if self.sess is None:
            if providers is None:
                try:
                    from ._ortcuda import providers as _prov
                    providers = _prov()
                except Exception:
                    providers = ["CPUExecutionProvider"]
            self.sess = ort.InferenceSession(str(model_path), providers=list(providers))
        self.input_name = self.sess.get_inputs()[0].name
        self._batch_ok = None
        self.last_vis = None

    # ---------- 预处理 ----------
    @staticmethod
    def _blob(faces):
        import cv2
        out = []
        for f in faces:
            r = cv2.resize(f, (SIDE, SIDE), interpolation=cv2.INTER_LINEAR)
            rgb = r[:, :, ::-1].astype(np.float32) / 255.0
            out.append(((rgb - 0.5) / 0.5).transpose(2, 0, 1))
        return np.stack(out).astype(np.float32)

    # ---------- 对外接口 ----------
    def landmarks68_batch(self, faces):
        """一批脸部裁剪图（任意边长）→ 每张 (68,2) 在输入图坐标里的 68 点。"""
        if not faces:
            return []
        if self._batch_ok is False:
            return [self.landmarks68(f) for f in faces]
        try:
            outs = self.sess.run(None, {self.input_name: self._blob(faces)})
            pts = np.asarray(outs[0])
            if pts.shape[0] != len(faces):
                self._batch_ok = False
                return [self.landmarks68(f) for f in faces]
            self._batch_ok = True
            self.last_vis = outs[1] if len(outs) > 1 else None
        except Exception:
            self._batch_ok = False
            return [self.landmarks68(f) for f in faces]
        res = []
        for i, f in enumerate(faces):
            h, w = f.shape[:2]
            p = pts[i].reshape(68, 2).astype(np.float64) * np.array([w, h], np.float64)
            res.append(p)
        return res

    def landmarks68(self, face_bgr):
        """单张裁剪图 → (68,2)，输入图象素坐标。"""
        outs = self.sess.run(None, {self.input_name: self._blob([face_bgr])})
        pts = np.asarray(outs[0])[0].reshape(68, 2).astype(np.float64)
        if len(outs) > 1:
            self.last_vis = outs[1]
        h, w = face_bgr.shape[:2]
        return pts * np.array([w, h], np.float64)
