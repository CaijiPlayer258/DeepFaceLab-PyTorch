# 53 · 检测器地图：4.1 到底用哪套，哪些是遗留

> 写这份文档的原因：已经有好几次（包括 AI 助手）去改 `app/engine/mainscripts/Extractor.py`
> 的检测逻辑，改完发现「没人调」——因为 4.1 的切脸根本不走那个文件。
> 本文把「谁在用、谁只是躺在仓库里」一次写清。**改动前先查这张表。**

---

## 一句话结论

**4.1 的切脸只用两个检测器：`TinyMog`（默认）和 `RetinaFace_10g`。全是 ONNX，
在 `weights/` 根下。S3FD / FAN 属于 4.0 引擎遗留在仓库里的 CLI 路径，4.1 前端不走。**

---

## 实际在跑的链路

```
前端「提取器」页
  -> server/backend_extract/routes.py          请求入口（校验目录/视频、起 job）
  -> server/backend_extract/align_stream.py    _align_stream()  ★ 唯一会写 DFLJPG 的路径
       |
       +-- server/backend_extract/detectors.py      检测器工厂 + 2D106 + XSeg 缓存
       |     detector_key(name)        界面名 -> 规范名（tinymog / retinaface_10g）
       |     _get_fast_detector()      TinyMog
       |     _get_heavy_detector()     RetinaFace_10g
       |     _get_landmarks106()       insightface_2d106.onnx
       |     _get_xseg()               遮罩
       |
       +-- server/_vision/detect.py               真正的推理实现
       |     TinyMogDet                   letterbox 640 + 批量
       |     RetinaFaceDet                自己 letterbox
       |
       +-- server/_vision/align.py                对齐几何
             align_face()                5 点仿射（粗裁/对照）
             align_fit() / align_mat_from_68()   68 点终裁（umeyama，等比）
             align_face_68()             写盘用的就是它
             write_dfljpg()              JPEG + APP15 元数据
```

另有一条**项目流水线**的切脸（帧目录 -> aligned），同样用 `_vision`：

```
server/backend_merge/stage_faces.py           项目流水线的切脸（也写 DFLJPG）
```

**结论：要改检测/对齐，改 `server/_vision/` 和 `server/backend_extract/`。**

---

## 检测器（`detectors.py`）

```python
DEFAULT_DETECTOR = "tinymog"

_DET_ONNX = {"tinymog": "tinymog.onnx", "retinaface_10g": "retinaface_10g.onnx"}
```

| 界面名 | 规范名 | 权重文件 | 备注 |
|---|---|---|---|
| TinyMog（默认） | `tinymog` | `weights/tinymog.onnx` + `tinymog.onnx.data` | 快，0.3 MB + 2.4 MB 外部权重 |
| Retina（质量优先） | `retinaface_10g` | `weights/retinaface_10g.onnx` | 慢一些，检出更稳 |
| ~~RetinaFace_500m~~ | — | — | **4.1 已移除**，点名会 400，不静默回退 |

别名：`det_10g` / `retinaface` / `retinaface10g` -> `retinaface_10g`。
未知名字直接抛 400，不做「就近找个能用的顶上」。

2D106（68 点的来源）：`weights/insightface_2d106.onnx`。
**写进 DFLJPG 的 68 点必须来自 2D106**，5 点只用来求对齐矩阵。

---

## 4.0 遗留（4.1 前端不走，但仓库里还在）

| 文件 | 状态 | 谁会调 |
|---|---|---|
| `app/engine/mainscripts/Extractor.py` | 4.0 引擎的子命令实现 | **只有** `app/engine/main.py` 的 `extract` 子命令（`Extractor.main(...)`） |
| `app/engine/facelib/S3FDExtractor.py` | S3FD 封装 | 上面那个文件；**`S3FD.npy` 在仓库里已不存在** |
| `app/engine/facelib/FANExtractor.py` | FAN 68 点 | 同上；权重同样缺失 |

也就是说：**从 4.1 界面点「开始提取」，永远不会走到这三个文件。**

### 但 `facelib` 本身没死

`server/` 侧仍有 10 个文件 `import facelib`，用的都是**几何/类型**，不是检测器：

```
server/_vision/align.py
server/backend_merge/compose.py, compose_gpu.py
server/backend_merge/pass_swap.py, stage_pred.py, preview_worker.py
server/backend_merge/pipeline_project.py, pipeline_fused.py, pipeline_stages.py
server/backend_oneshot/oneshot.py
```

主要用到 `LandmarksProcessor.get_transform_mat` / `transform_points` / `get_image_hull_mask`
和 `FaceType` —— 因为 aligned 画布要**和 facelib 逐位等价**（见 `24-ALIGN-WHOLEFACE.md`）。
**这些不能删。**

---

## 常见误解（都踩过）

**① 「检测器是 S3FD」**
不对。S3FD 只在 4.0 的 CLI 路径里，4.1 是 TinyMog / RetinaFace_10g。

**② 「改 `mainscripts/Extractor.py` 就能改切脸」**
改了没人调。那个文件里的 `rects_stage` 还会试 0/90/180/270 四个角度旋转，
看起来很像「切脸主逻辑」，但它只服务 `python main.py extract`。

**③ 「`facelib/S3FDExtractor.py` 存在就是在用」**
存在 ≠ 在用。判断标准只有一个：**谁 import 它、从哪条路径能走到**。

**④ 「`app/engine/Extractor/` 也是我们的」**
那个目录（如果还在）是 **DFL 官方 2.0 的文档**，里面写「RetinaFace / YOLOv8-Face 暂未实现」，
那是 2.0 的状态，和 4.1 无关。

---

## 排查切脸问题时的正确入口

| 症状 | 先看 |
|---|---|
| 检出数太少 / 0 | `align_stream.py` 的目录扫描（`_files` 到底列了什么） |
| 切出来形状怪 | `_vision/align.py` 的 `align_fit` / `align_face_68` |
| 元数据不对 | `align_face_68` 的 `meta` + `write_dfljpg` |
| 想换检测器 | `detectors.py` 的 `_DET_ALIAS` / `_DET_ONNX` / `_get_detector` |
| 想看检测器实际跑多久 | `server/backend_bench/routes.py` 里的 `TinyMogDet` 基准 |

**验证「改了到底有没有生效」的办法**：`_align_stream` 每次运行都会打一行

```
[align] 完成：DFL_ALIGN=68 帧=N 脸=M 跳过=K 墙钟=...s
```

这一行只由 `server/backend_extract/align_stream.py` 产出。看到它，说明走的是 4.1 这条链；
没看到，说明走的是别的路径（比如 4.0 的 CLI）。
