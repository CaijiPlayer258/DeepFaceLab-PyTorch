"""TensorRT 引擎的编译与查找（BF16）。

命名规则（用户定的）：引擎文件名里带**原 ONNX 的 MD5** 和 **SM 版本**，
所以用户换了模型文件，软件一眼就能看出"引擎和 onnx 对不上"。

    <模型名>_<md5 前 12 位>_sm<SM>.bf16.engine
    例：xseglite_3f2a91c4d0e5_sm1200.bf16.engine

SM 编号按"主版本*100 + 次版本*10"：
    30 系 = 8.6  → sm860
    40 系 = 8.9  → sm890
    50 系 = 12.0 → sm1200

为什么不只靠 MD5：同一个 onnx 在不同架构上编译出来的引擎二进制不通用，
换显卡后必须重编。所以两个都对上才算"已编译"。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

# 需要编译的模型（路径相对 _engine_roots() 里的某个根）。
#   · "workspace/model/..." → 根 1 = <仓库>/workspace（可训练的遮罩模型住那儿）
#   · 其余平铺名            → 根 2 = <仓库>/weights（权重全部平铺在根下，没有模型子目录）
MODEL_SPECS = [
    # name, 相对路径候选, 是否每次校验 MD5
    ("xseglite", ["workspace/model/XSegLite/xseglite.onnx", "workspace/model/XSegLite/XSegLite.onnx"], True),
    ("xseg",     ["workspace/model/XSeg/XSeg.onnx"], True),
    ("tinymog",  ["tinymog.onnx"], False),
    ("retinaface_10g", ["retinaface_10g.onnx"], False),
    ("insightface_2d106", ["insightface_2d106.onnx"], False),
    # HRFFA 高角度鲁棒 68 点（替代 2D106，整头/粗裁方图输入，动态 batch）
    ("hrffa68", ["hrffa_vitt_ibug68_256.onnx"], False),
    # 人脸特征（身份聚类用）：13 MB，比 r50 快 5 倍
    ("arcface_mbf", ["arcface_mbf.onnx"], False),
    # 性别分类（合成器的性别过滤用）：1.3 MB，96×96 输入，输出 [男, 女, 年龄/100]
    ("genderage", ["genderage.onnx"], False),
]

# 动态维（batch）的模型必须给优化档位，否则 TRT 拒绝构建：
#   "Network has dynamic or shape inputs, but no optimization profile has been defined"
# 值是 (min, opt, max)，维度顺序与 onnx 输入一致。
# 档位越少编得越快：TensorRT 要为每个档位各搜一遍 tactic。
#   · 遮罩永远单张跑 → 单档位（min=opt=max），编译 ~10 s
#   · TinyMog 会按 batch 4 批量跑 → 需要到 4，编译 ~23 s
PROFILES = {
    "tinymog": [(1, 3, 640, 640), (8, 3, 640, 640), (8, 3, 640, 640)],   # batch 上限 8,
    "xseglite": [(1, 3, 256, 256), (1, 3, 256, 256), (1, 3, 256, 256)],
    "xseg": [(1, 3, 256, 256), (1, 3, 256, 256), (1, 3, 256, 256)],
    # 检测/关键点模型也是动态输入（batch 或 H/W），我们永远只喂固定尺寸 → 单档位
    "retinaface_10g": [(1, 3, 640, 640), (1, 3, 640, 640), (1, 3, 640, 640)],
    "insightface_2d106": [(1, 3, 192, 192), (8, 3, 192, 192), (8, 3, 192, 192)],   # batch 上限 8,
    "hrffa68": [(1, 3, 256, 256), (8, 3, 256, 256), (8, 3, 256, 256)],
    # 特征提取按 bs=32 跑；min 给 1，单张时也能用同一份引擎
    "arcface_mbf": [(1, 3, 112, 112), (32, 3, 112, 112), (32, 3, 112, 112)],
    # 性别分类：batch 维是动态的（onnx 输入 [None,3,96,96]），给单张到 8 的档位
    "genderage": [(1, 3, 96, 96), (8, 3, 96, 96), (8, 3, 96, 96)],
}

# 每颗模型该编什么精度 —— 这不是全局开关，是按**瓶颈**定的（docs/41-ENGINE-PRECISION.md）：
#   · XSegLite（快速档）是算力瓶颈：INT8 实测 2.458 → 1.367 ms，
#     质量 IoU 0.9861 / 二值一致 99.64% / MAE 0.0036（软标签，边缘抖动会被训练平滑）
#   · **XSeg（精细档）不编 INT8**：同一台机器实测 IoU 只有 0.9277（二值一致 98.13%），
#     而它存在的理由就是比 Lite 准 —— 为了速度把准头丢掉 7%，等于把这个档的意义抹平
#     （对比：XSegLite INT8 0.9861 vs XSeg INT8 0.9277，同一批 60 张对齐脸、同一条预处理）
#   · 检测是 launch 瓶颈，而且**量化会毁掉坐标**：tinymog int8 vs bf16 实测
#     5 点 max 22.1 px / 中位 8.45 px、框 max 33.1 px，速度却只快 2.6%
#     （40 帧真实画面，1080×1920）→ 明确不编；该吃的是 CUDA Graph
#   · 特征点是**硬坐标**：INT8 会让关键点漂移 2.26 px（最大 9.33）→ 明确否决
#   · 人脸超分（GPEN）256 的 9.5ms 已经够；dfm 只走 onnxruntime → 都不编
INT8_MODELS = ("xseglite",)


def precision_for(name: str) -> str:
    """这颗模型该编哪种引擎。编译入口和状态表都走这里，别再各自写死 bf16。"""
    return "int8" if str(name) in INT8_MODELS else "bf16"


def calib_dirs(workspace):
    """INT8 校准集目录：优先 dst 的对齐脸，再 src。

    必须是**真实对齐脸** —— 合成数据/噪声会把激活范围估偏，校准出来的 scale 不可用
    （docs/09-PERF.md 第 5 节：校准集用真实对齐脸，200 张）。
    """
    ws = Path(workspace)
    out = [ws / "data_dst" / "aligned", ws / "data_src" / "aligned"]
    return [str(p) for p in out if p.is_dir()]


_MD5_CACHE = {}


def md5_of(path, limit=None):
    """文件 MD5（前 12 位）。同一路径只算一次，进程内缓存。"""
    key = (str(path), limit)
    if key in _MD5_CACHE:
        return _MD5_CACHE[key]
    h = hashlib.md5()
    with open(str(path), "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    v = h.hexdigest()[:12]
    _MD5_CACHE[key] = v
    return v


def sm_tag():
    """当前 GPU 的 SM 编号（主*100 + 次*10）；拿不到返回 None。"""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        major, minor = torch.cuda.get_device_capability(0)
        return int(major) * 100 + int(minor) * 10
    except Exception:
        return None


def engine_dir(workspace):
    d = Path(workspace) / "_engines"
    d.mkdir(parents=True, exist_ok=True)
    return d


def trt_version():
    """TensorRT 版本串（如 101303）。引擎二进制不跨大版本通用，所以也进文件名。"""
    try:
        import tensorrt as trt
        return trt.__version__.replace(".", "")[:6]
    except Exception:
        return "0"


def engine_path(workspace, name, onnx_path, sm=None, precision="bf16"):
    """precision: bf16（默认）/ int8。文件名里带精度，两种引擎可以并存。"""
    sm = sm or sm_tag()
    if sm is None:
        return None
    return engine_dir(workspace) / ("%s_%s_sm%d_trt%s.%s.engine"
                                    % (name, md5_of(onnx_path), sm, trt_version(), precision))


def find_models(workspace, roots):
    """在若干根目录里找 MODEL_SPECS 里列的 onnx，返回 [{name, onnx, md5, ...}]。

    roots 见 routes_trt._engine_roots()：[WORKSPACE, weights 根, 仓库根]。
    weights/ 是平铺的，所以这里只有文件名，没有 onnx/<模型>/ 前缀。
    """
    out = []
    for name, rels, verify in MODEL_SPECS:
        found = None
        for root in roots:
            for rel in rels:
                p = Path(root) / rel
                if p.is_file():
                    found = p
                    break
            if found:
                break
        if found is None:
            out.append({"name": name, "onnx": None, "verify": verify})
            continue
        out.append({"name": name, "onnx": str(found), "verify": verify})
    return out


def _spec_rels(name):
    """MODEL_SPECS 里这个模型的 onnx 相对路径候选。"""
    for _n, rels, _v in MODEL_SPECS:
        if _n == name:
            return list(rels)
    return []


def _manifest_paths():
    """weights/manifest.json 里的文件相对路径（拿不到就空表）。"""
    try:
        from .._paths import weights_dir
        for cand in (Path(weights_dir()) / "manifest.json",
                     Path(__file__).resolve().parents[3] / "weights" / "manifest.json"):
            if cand.is_file():
                data = json.loads(cand.read_text(encoding="utf-8", errors="replace"))
                return [str(e.get("path") or "") for e in (data.get("files") or [])]
    except Exception:
        pass
    return []


def weight_files_for(name, manifest_paths=None):
    """这个引擎模型缺 onnx 时要下载哪些 weights 文件（manifest 里的 path）。

    只有权重在 weights/ 平铺的那几颗（tinymog / retinaface_10g / insightface_2d106 /
    hrffa68 / arcface_mbf）能下；xseglite / xseg 是 workspace/model 下用户自己训练的
    遮罩模型 → []。同名伴随文件（tinymog.onnx.data）一起带上。
    """
    paths = manifest_paths if manifest_paths is not None else _manifest_paths()
    out = []
    for rel in _spec_rels(name):
        if str(rel).startswith("workspace/"):
            continue                      # workspace/model 下是用户自己训练的，没有可下载的文件
        hit = [p for p in paths if p == rel or p.startswith(rel + ".")]
        if not hit:
            # ★ 默认值写在代码里：用户手上的 weights/manifest.json 可能是旧版（缺新模型条目）
            #   → 以前 weight_files 为空，前端显示成「缺权重」/「编译」，实际也拉不到。
            #   这里按 MODEL_SPECS 里的文件名兜底（同目录伴随文件如 .data 仍从 manifest 取）。
            hit = [rel]
        for p in hit:
            if p not in out:
                out.append(p)
    return out


def status(workspace, roots):
    """给前端的状态表：每个模型的 onnx 是否存在、引擎是否就绪/过期。"""
    sm = sm_tag()
    rows = []
    _mpaths = None
    for item in find_models(workspace, roots):
        row = {"name": item["name"], "onnx": item["onnx"], "verify": item["verify"],
               "sm": sm, "md5": None, "engine": None, "state": "no-model", "size_mb": None}
        if item["onnx"] is None:
            if _mpaths is None:
                _mpaths = _manifest_paths()
            row["weight_files"] = weight_files_for(item["name"], _mpaths)
            rows.append(row)
            continue
        p = Path(item["onnx"])
        row["md5"] = md5_of(p)
        row["size_mb"] = round(p.stat().st_size / (1024 * 1024), 1)
        if sm is None:
            row["state"] = "no-gpu"
            rows.append(row)
            continue
        # 按这颗模型**该用的精度**去查引擎：以前一律按 bf16 查，于是 xseglite 明明
        # 跑的是 int8 引擎，引擎页却永远拿 bf16 那份说「就绪」—— 看到的不是在用的。
        row["precision"] = precision_for(item["name"])
        eng = engine_path(workspace, item["name"], p, sm, precision=row["precision"])
        row["engine"] = str(eng)
        if eng.is_file():
            row["engine_mb"] = round(eng.stat().st_size / (1024 * 1024), 1)
            row["state"] = "ready"
        else:
            # 同名的旧引擎（别的 md5 / 别的 sm）存在 → 说明是"过期"而不是"从没编过"
            stale = list(engine_dir(workspace).glob("%s_*.engine" % item["name"]))
            row["state"] = "stale" if stale else "missing"
        rows.append(row)
    return {"sm": sm, "dir": str(engine_dir(workspace)), "models": rows}


# 每次使用前都必须核对 MD5 的模型（用户口径：遮罩模型安全第一）
VERIFY_ALWAYS = {"xseglite", "xseg"}
_FRESH = {}          # (name, path) -> (md5, 时间戳)
_FRESH_TTL = 10.0    # 10 秒内重复调用不再重算，避免每张图都读 18 MB


def md5_fresh(name, path, ttl=_FRESH_TTL):
    """按策略取 MD5：遮罩类模型每次校验（10 秒内复用），其它用进程内缓存。"""
    key = (name, str(path))
    now = __import__("time").time()
    if name in VERIFY_ALWAYS:
        hit = _FRESH.get(key)
        if hit and (now - hit[1]) < ttl:
            return hit[0]
        v = md5_of(path, limit=None) if False else _md5_direct(path)
        _FRESH[key] = (v, now)
        return v
    return md5_of(path)


def _md5_direct(path):
    """不走缓存的 MD5（校验策略用）。"""
    h = hashlib.md5()
    with open(str(path), "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:12]


_WARNED = set()

# 每种"没命中/加载失败"只讲一次，避免每帧刷屏
_TRT_LOGGED = set()


def _trt_log(key, msg):
    if key in _TRT_LOGGED:
        return
    _TRT_LOGGED.add(key)
    print("[TRT] " + msg, flush=True)


def _note(info, **kw):
    """把「用了哪个后端、为什么」写进调用方传进来的 dict（可观测性用，不参与控制流）。"""
    if isinstance(info, dict):
        try:
            info.update(kw)
        except Exception:                                      # noqa: BLE001
            pass


def try_engine(workspace, name, onnx_path, sm=None, precision="bf16", use_graph=False,
               graph_max_batch=None, info=None, own_stream=None):
    """有匹配的引擎（MD5 + SM + TRT 版本都对）就返回 TrtSession，否则 None。

    info: 可选 dict，函数会往里写「这次到底用了什么、没命中是为什么」：
        {"backend": "trt"|"ort", "engine": 引擎文件名, "engine_path": 绝对路径,
         "precision": "int8"|"bf16"|"", "md5": onnx 的 md5 前 12 位, "sm": SM 编号,
         "trt": TRT 版本串, "reason": 一句话原因, "providers": [...]}
    遮罩阶段要把这些回显到 status / 日志里 —— 以前「明明是 onnxruntime 在跑」
    只能靠 print 出来的一行 [TRT] 猜，接口上是看不见的。
    老调用方不传 info 时行为完全不变。

    precision 可以是单个值或列表：按顺序找，先用 int8、没有再退 bf16。
    这是运行时的唯一入口：拿到 None 就继续走 onnxruntime。

    所有"没命中"的原因都会打一行 [TRT] 日志（以前是纯静默返回 None，
    所以"int8 引擎明明躺在目录里却没生效"这种事没人发现得了）。
    """
    precs = [precision] if isinstance(precision, str) else list(precision)
    _note(info, backend="ort", engine="", engine_path="", precision="", md5=None,
          sm=None, trt=None, tried=[], name=str(name), onnx=str(onnx_path), reason="")
    try:
        sm = sm or sm_tag()
    except Exception as e:                                     # noqa: BLE001
        _note(info, reason="取 SM 版本失败（%r）" % (e,))
        _trt_log((name, "sm"), "%s: 取 SM 版本失败（%r）→ 回退 onnxruntime" % (name, e))
        return None
    if sm is None:
        _note(info, sm=None, reason="torch.cuda 不可用，拿不到 SM")
        _trt_log((name, "nogpu"), "%s: torch.cuda 不可用，拿不到 SM → 回退 onnxruntime" % name)
        return None
    try:
        md5 = md5_fresh(name, onnx_path)
    except Exception as e:                                     # noqa: BLE001
        _note(info, sm=sm, reason="算 onnx MD5 失败（%r）" % (e,))
        _trt_log((name, "md5", str(onnx_path)),
                 "%s: 算 onnx MD5 失败（%r）→ 回退 onnxruntime" % (onnx_path, e))
        return None
    trt_v = trt_version()
    d = engine_dir(workspace)
    tried = []
    missed = []
    _note(info, sm=sm, md5=md5, trt=trt_v, engine_dir=str(d))
    for prec in precs:
        p = d / ("%s_%s_sm%d_trt%s.%s.engine" % (name, md5, sm, trt_v, prec))
        tried.append(p.name)
        _note(info, tried=list(tried))
        if not p.is_file():
            missed.append(prec)
            continue
        try:
            from .._trt_session import TrtSession
            # graph_max_batch 必须传下去：以前这里把它丢了，TrtSession 永远拿到默认值 1，
            # 于是「按 batch 分桶建 CUDA Graph」（app.py 里 TinyMogDet(graph_max_batch=8)）
            # 从来没生效过 —— batch>1 单纯推理能跑，但没有图重放，还顺手踩到
            # _trt_session 那条日志的 %-格式化 bug（batch>1 直接 TypeError）。
            sess = TrtSession(str(p), use_graph=use_graph,
                              graph_max_batch=(1 if graph_max_batch is None
                                               else int(graph_max_batch)),
                              # own_stream=True：检测器独占一条 CUDA 流，不和 torch 抢默认流。
                              # 这是 use_graph 互撞（captures_underway.empty()）的另一半 ——
                              # 两条路共用一个流时，TRT 的捕获会把 torch 的捕获踩掉。
                              own_stream=own_stream)
        except Exception as e:                                 # noqa: BLE001
            _note(info, reason="引擎 %s 加载失败（%r）" % (p.name, e))
            _trt_log((name, prec, p.name),
                     "%s: 引擎 %s 加载失败（%r）→ 试下一种精度" % (name, p.name, e))
            continue
        _trt_log((name, "hit", p.name),
                 "%s: 命中 %s 引擎 %s（md5=%s sm=%d trt%s）%s"
                 % (name, prec, p.name, md5, sm, trt_v,
                    ("；%s 引擎不存在，已按顺序回退" % "/".join(missed)) if missed else ""))
        sess.precision = prec
        _note(info, backend="trt", engine=p.name, engine_path=str(p), precision=prec,
              md5=md5, sm=sm, trt=trt_v,
              reason=("命中 %s 引擎 %s" % (prec, p.name))
                     + ("；%s 引擎不存在，已按顺序回退" % "/".join(missed) if missed else ""),
              providers=["TensorrtExecutionProvider"])
        return sess

    # 没命中：把"到底缺什么"说清楚（md5 变了？SM 变了？TRT 版本变了？文件还是旧命名？）
    siblings = []
    try:
        siblings = sorted(x.name for x in d.glob("%s_*.engine" % name))
    except Exception:                                          # noqa: BLE001
        pass
    legacy = [x.name for x in d.glob("%s_*.engine" % name) if "trt" not in x.name] if siblings else []
    detail = ""
    if siblings:
        detail = "；目录里同名的引擎：%s" % ", ".join(siblings[:4]) + ("" if len(siblings) <= 4 else " …")
    if legacy:
        detail += "（其中 %s 是旧命名，不含 md5/SM/trt，永远不会被命中）" % ", ".join(legacy[:3])
    _note(info, backend="ort", engine="", engine_path="", precision="", md5=md5,
          sm=sm, trt=trt_v,
          reason=("没有 md5=%s sm=%d trt%s 的 %s 引擎（找过 %s）"
                  % (md5, sm, trt_v, "/".join(precs), ", ".join(tried))) + detail)
    _trt_log((name, "miss", md5, sm, trt_v),
             "%s: 没有 md5=%s sm=%d trt%s 的 %s 引擎（找过 %s）%s → 回退 onnxruntime"
             % (name, md5, sm, trt_v, "/".join(precs), ", ".join(tried), detail))
    return None
