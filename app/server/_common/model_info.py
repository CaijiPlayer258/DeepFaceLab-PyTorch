# -*- coding: utf-8 -*-
"""模型档案：读 *_data.dat / 训练预览 / 架构规格表 / GPU 探测（从 app/server/app.py 切出）。

只看不改：这一层把磁盘上的模型「说清楚」—— iter、loss 曲线、预览图、架构与规格表、
显存推荐档位、可改/不可改的参数白名单。真正起训练进程的是 _common/runctl.py。

函数体 / 注释逐字节照抄 app.py；只有一处包内相对 import 的深度（_legacy）。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

# _safe_model_name 在名字非法时抛 400 让用户看到原因 —— 缺这个 import 会变成 500
# （NameError: name 'HTTPException' is not defined），前端只剩 Internal Server Error。
from fastapi import HTTPException

from .bootstrap import _NO_WINDOW
from .paths import ROOT, WORKSPACE, _DFL_ROOT


# ============================================================
# 模型训练参数：读写 *_data.dat 里的 options
# 结构性字段（分辨率/维度/架构）创建后不可改，白名单挡掉
# ============================================================
# 只有 archi / face_type 是「创建后不可改」的结构参数：必须和
# routes_models._STRUCTURAL_KEYS、前端 collectCfgPatch 的 STRUCT 三处一致，
# 否则就是「界面能改、发上去存不进去」。
# gan_power / true_face_power / face_style_power / models_opt_on_gpu 以前被误列在这里：
# 它们是每次训练都能改的损失权重 / 放置开关（前三个还在 _HOT_OPTIONS 里），
# 结果界面上能改、发上来却被 400 整单拒绝，同一次保存里的其它参数也跟着全失败。
# ★ 2026-12 起：resolution + 四个维度（e/ae/d/d_mask）**放开可改** —— 训练启动时
#   自动转换：分辨率重采样 inter（resize_inter），维度走 resize_dims 的 Net2Wider。
_CFG_STRUCTURAL = {"archi", "face_type"}


def _model_dat(name: str):
    md = WORKSPACE / "model"
    cands = sorted(md.glob(name + "_*_data.dat"))
    return cands[0] if cands else None




# 与 4.0 Trainer.py 的 _HOT_KEYS 一一对应：这些参数训练中改会立即生效，
# 其余（分辨率/架构/维度/batch/优化器/预训练…）必须重启训练。
_HOT_OPTIONS = {
    "crash_threshold", "backup_interval", "max_backups", "accum_steps",
    "face_style_power", "bg_style_power",
    "masked_training", "blur_out_mask", "eyes_mouth_prio", "uniform_yaw",
    # 学习率调度：优化器每步读这些属性（lr_cos / lr_total_steps / lr_warmup_steps /
    # _lr_factor / _lr_patience / _lr_min_ratio）→ 训练中改立刻生效
    "lr", "lr_cos", "lr_total_steps", "lr_warmup_steps",
    "lr_plateau_factor", "lr_plateau_patience", "lr_plateau_min_ratio",
    "random_src_flip", "random_dst_flip", "random_hsv_power",
    "random_warp", "random_occlusion", "random_noise",
    "random_color_power", "random_color_alg",
    "ct_mode",
    # 刚性形变范围
    "rotation_range", "scale_range", "t_range",
    # 眼睛 / 嘴巴缩放、边缘增强
    "eyes_scale", "mouth_scale", "edge_enhance_power",
    # 身份损失：引擎每步读 self.options，训练中改立即生效。
    # vgg_perceptual_power 不在这里 —— 它的 extractor 只在 __init__ 里建一次，
    # 放进来就是"界面说立即生效、实际不动"（写这行的时候已经踩过一次）。
    "id_loss_power",
    # 固定判别器两项：每步读 self.options，模块惰性加载 → 可热改
    "fixed_d_feature_power", "fixed_d_logit_power",
    # 每步读 options 的开关 / 调度
    "nan_guard",            # _opt_step_with_nan_guard / precision 每步读
    "preview_grade_alg",    # 预览时读
    "target_iter",          # 每步查 model.target_iter
    "gradient_checkpointing",  # 每步读（只换执行路径，数学等价）
    "clipgrad",             # 优化器 clipnorm 每步读 → 热改所有优化器
    "write_train_log",      # 每行读 options
    "write_preview_history",  # 保存预览时读 model 属性
    "vgg_perceptual_power", # 每步读；从 0 开启会懒建 extractor
    "gan_power",            # 每步读（判别器已存在时）
    "true_face_power",      # 每步读（code_discriminator 已存在时）
    # Inter code 分布日志间隔
    "log_code_stats",
}
# ---------------- 模型库 ----------------
MODEL_DIR = WORKSPACE / "model"
CACHE_DIR = MODEL_DIR / ".cache"


def _read_dat(dat_path: Path) -> dict:
    """读 *_data.dat：iter / options / loss_history / sample_for_preview。

    TF 时代（DFL 1.x / 2.0）的 dat 在这里就被翻成 4.1 的 options 形状：裸 pickle 读出来
    的 learn_mask / ed_ch_dims / face_type 全名，引擎不认、参数页也不认。键名与取值
    规则只有 app/engine/core/legacy_dat.py 一份出处，见 server/_legacy.py。
    """
    return _read_dat_info(dat_path)[0]


def _read_dat_info(dat_path: Path):
    """(完整 dat, 迁移信息)。

    迁移信息是给界面用的那一条：detected / counts / report / 权重现状 / 可复制的
    转权重命令。新格式 dat 返回 detected=False，一个字都不改。
    """
    from .._legacy import notice, read_dat
    data, _info = read_dat(dat_path)
    try:
        return data, notice(dat_path)      # 命中缓存，只多一次 glob
    except Exception:
        return data, _info


# loss_history 的列顺序（由 Model_SAEHD.onTrainOneIter 决定）。
# 新增项一律往后追加，不要插在中间 —— 否则老 dat 的列会错位。
# ⚠ 这个元组必须和 Model_SAEHD.onTrainOneIter 的 _out 列表逐项一致（那 3 个主列除外）。
# 少一项 = 那一列在「静态路径」（刷新页面 / 模型页）上查不到，曲线凭空消失；
# 因为实时路径读的是 runctl 的完整 15 列，两条路的数据源不同，很容易只改一边。
# ★ 必须和 Model_pytorch.py 的 _KEYS 逐字对齐（后端写 loss_history 的顺序）。
#   这里曾经漏了 fixed_d_feat / fixed_d_feat_dst / fixed_d_logit 三项 —— 后果是
#   dat 里明明写了这三列，前端折线图读不到、图例也不显示，看起来像「功能没生效」。
#   同一份表在 26-train-live.js 的 PKEYS 里还有一份（那边解析实时日志行），
#   加字段时三处都要改。
_LOSS_PART_KEYS = ("dssim", "mse", "em", "mask", "edge", "vgg", "id", "style",
                   "masked_gan", "d_gan", "g_gan",
                   "fixed_d_feat", "fixed_d_feat_dst", "fixed_d_logit")
_LOSS_PART_BASE = 3      # 前 3 列是 src_loss / dst_loss / gan_loss


def _spark(loss_history, n=800):
    """取最后 n 次迭代，拆成 src / dst / gan 三条主曲线 + 各损失分量。

    gan 是 GAN 判别器的 BCE loss（0.693 = 在瞎猜）。GAN 关着时恒 0，
    前端按「有没有非零值」决定画不画，不占地方。

    parts 是逐项损失（dssim / mse / em / mask / edge / vgg / id / style），
    只有新版本的 dat 才有这些列；老 dat 每行只有 3 列，parts 全为空数组，
    前端据此不画分量图。

    ★ n 从 2500 降到 800。

    前端那块画布只有 600 像素宽 —— 2500 个点在每个像素上堆 4 个，画不出
    任何额外细节，只是让浏览器多画 3 倍顶点。实测训练页那个标签页会占掉
    91.5% 的 GPU 3D 引擎（关掉就回到 8.2%），训练步时 269 → 572 ms。

    2500 → 800 之后单次传输的 JSON 也小 68%，配合前端的抽稀一起用。
    老调用方如果显式传 n 不受影响。
    """
    tail = loss_history[-n:] if len(loss_history) > n else loss_history
    src, dst, gan = [], [], []
    parts = {k: [] for k in _LOSS_PART_KEYS}
    has_parts = False
    for e in tail:
        if not (isinstance(e, (list, tuple)) and len(e) >= 2):
            continue
        try:
            src.append(round(float(e[0]), 5))
            dst.append(round(float(e[1]), 5))
            gan.append(round(float(e[2]), 5) if len(e) >= 3 else 0.0)
        except Exception:
            continue
        for _i, _k in enumerate(_LOSS_PART_KEYS):
            _idx = _LOSS_PART_BASE + _i
            if len(e) > _idx:
                try:
                    parts[_k].append(round(float(e[_idx]), 6))
                except Exception:
                    parts[_k].append(0.0)
                has_parts = True
            else:
                parts[_k].append(0.0)
    if not has_parts:
        parts = {}
    return {"src": src, "dst": dst, "gan": gan, "parts": parts}


def _preview_png(dat: dict, out: Path) -> bool:
    """sample_for_preview 里是一条 (n,3,H,W) 的 float32 序列，通道是 BGR。
       拼成一条横图，前端再按 index 切片。"""
    try:
        import numpy as np
        from PIL import Image

        sp = dat.get("sample_for_preview")
        if not sp:
            return False
        arr = np.asarray(sp[0][0], dtype=np.float32)
        if arr.ndim != 4 or arr.shape[1] != 3:
            return False
        n, _, h, w = arr.shape
        strip = Image.new("RGB", (w * n, h), (0, 0, 0))
        for i in range(n):
            img = np.clip(arr[i], 0.0, 1.0)
            rgb = img[::-1].transpose(1, 2, 0)          # BGR -> RGB
            strip.paste(Image.fromarray((rgb * 255.0).astype(np.uint8), "RGB"), (i * w, 0))
        out.parent.mkdir(parents=True, exist_ok=True)
        strip.save(out, "PNG", optimize=True)
        return True
    except Exception:
        return False


def _read_params_cache(dat_path: Path):
    """读 4.0 写的 <model>_data.dat.params（1.7KB）。

    指纹（size + mtime_ns）必须和 data.dat 对得上 —— 4.0 那边改了文件就会作废，
    这里也照同样规则判，避免拿过期参数去做模型卡片。
    """
    import pickle
    try:
        st = dat_path.stat()
        data = pickle.loads(Path(str(dat_path) + ".params").read_bytes())
        if data.get("version") != 1:
            return None
        if data.get("src_size") != st.st_size or data.get("src_mtime_ns") != st.st_mtime_ns:
            return None
        return data
    except Exception:
        return None


def _read_preview_json(dat_path: Path):
    """读 4.0 训练时写的 <model>_preview.json（loss 尾巴 + iter）。"""
    try:
        return json.loads(Path(str(dat_path)[: -len("_data.dat")] + "_preview.json").read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return None


def _preview_jpg(dat_path: Path) -> Path:
    return Path(str(dat_path)[: -len("_data.dat")] + "_preview.jpg")


def _cache_png_of(dat_path: Path) -> Path:
    """<模型名>.png —— 慢路从 sample_for_preview 拼出来的那张，和 /preview.png 同一个文件。"""
    name = str(dat_path.name)[: -len("_data.dat")]
    return CACHE_DIR / (name + ".png")


# 新格式 dat / 快路上的模型：legacy 字段的占位，保证 /api/models 里每条都同构
_NO_LEGACY = {
    "detected": False, "source": "params-cache", "counts": {}, "report": [],
    "reasons": [], "weights": {"torch": 0, "tf": 0, "pth": [], "npy": []},
    "needs_convert": False, "hint": "", "note": "", "command": "",
}


def _weights_kind(folder, model_name: str) -> str:
    """这份模型算「还没转成 torch」（npy）还是「已经是 torch」（pth）。

    判据不是「目录里有没有 decoder 的 .pth」—— 那只要有一个就算完。半套权重的
    状态（encoder/inter/decoder_src 转出来了、decoder_dst 没转）以前会被判成
    "pth"，模型卡于是把按钮画成「训练」，界面上**再没有转换入口**；而导出又会
    因为权重不齐被拒绝 —— 用户就卡在「导出说缺权重，却没有地方点转换」。
    现在按「每个 .npy 的模块是不是都有同名 .pth」判断：只要还有一个对不上，
    就仍然算 "npy"（= 卡片上还有「转换」按钮可以补齐）。
    """
    try:
        base = Path(folder)
        _pths = {p.stem for p in base.glob(model_name + "_*decoder*.pth")}
        _npys = {p.stem for p in base.glob(model_name + "_*decoder*.npy")}
        # .npy 都归档进 old/ 之后就只剩 .pth，此时按「已转换」算（不再有可转的东西）
        return "npy" if (_npys - _pths) else "pth"
    except Exception:
        return "pth"


def _fast_model_entry(dat_path: Path) -> dict:
    """两个小文件就够：参数缓存 + 预览快照。都不在就返回 None 走老路。

    老路要 pickle 整个 data.dat（122MB 的模型要 0.85s，每个模型每次保存后都要重来
    一遍）；新路读 1.7KB + 40KB，毫秒级。
    """
    params = _read_params_cache(dat_path)
    if params is None:
        return None
    name = dat_path.name[: -len("_data.dat")]
    model_name, _, archi_from_name = name.rpartition("_")
    if not model_name:
        model_name, archi_from_name = name, ""

    opt = params.get("options") or {}
    # 参数缓存偶尔是「半份」的：早期写入路径只塞了几个键，或者被外部脚本覆盖过。
    # 这种缓存不足以画卡片（会显示成“只有分辨率”），直接放弃快路、回落到解析 dat。
    if len(opt) < 10 or "ae_dims" not in opt:
        return None
    pj = _read_preview_json(dat_path)
    spark = {"src": [], "dst": [], "gan": []}
    if pj:
        tail = pj.get("loss_tail") or []
        spark = {"src": [round(float(e[0]), 5) for e in tail if len(e) >= 2],
                 "dst": [round(float(e[1]), 5) for e in tail if len(e) >= 2],
                 "gan": [round(float(e[2]), 5) if len(e) >= 3 else 0.0
                         for e in tail if len(e) >= 2]}

    # 预览图有两条落盘路：训练 save() 写的 <name>_preview.jpg，和 .cache/<name>.png
    # （慢路从 sample_for_preview 现拼的）。以前快路**只认 jpg** —— 于是「由 npy 转换来、
    # 没跑过训练」的模型永远 has_preview=False、preview_url=None，前端连 <img> 都不生成，
    # 而盘上那张 .cache/<name>.png 明明存在、/api/models/<name>/preview.png 也能返回它。
    # 这里两个都认。
    has_prev = (_preview_jpg(dat_path).is_file()
                or _cache_png_of(dat_path).is_file())
    dfm = dat_path.parent / (model_name + ".dfm")
    _archi = str(opt.get("archi", archi_from_name)).lower()
    return {
        "name": model_name,
        "archi": _archi,
        "archi_parsed": _archi_parts(_archi),
        "face_type_label": _FACE_LABELS.get(str(opt.get("face_type", "")), str(opt.get("face_type", ""))),
        "resolution": int(opt.get("resolution", 0) or 0),
        "face_type": str(opt.get("face_type", "")),
        "ae_dims": int(opt.get("ae_dims", 0) or 0),
        "e_dims": int(opt.get("e_dims", 0) or 0),
        "d_dims": int(opt.get("d_dims", 0) or 0),
        "mask_dims": int(opt.get("d_mask_dims", 0) or 0),
        "batch_size": int(opt.get("batch_size", 0) or 0),
        "bf16": str(opt.get("use_bf16", "False")) == "True",
        "optimizer": str(opt.get("optimizer", "")),
        "iter": int(params.get("iter", 0) or 0),
        "spark": spark,
        "has_dfm": dfm.exists(),
        "weights": _weights_kind(dat_path.parent, model_name),
        "trained_at": int(dat_path.stat().st_mtime),
        "has_preview": has_prev,
        "preview_url": ("/api/models/" + model_name + "/preview.png") if has_prev else None,
        # 走 .params 快路的模型一定是 4.1 自己训练出来的：没有 legacy 可言。
        # 字段保留是为了让界面只判断 legacy.detected，不用管接口来自哪条路。
        "legacy": dict(_NO_LEGACY),
    }


# 缓存里必须带版本：卡片字段是逐步加的（ae_dims / e_dims / d_dims 就是后补的），
# 老缓存没有这些键，命中后会一直显示“只有分辨率”，直到 dat 的 mtime 变化才刷新。
_ENTRY_VER = 2


def _model_entry(dat_path: Path) -> dict:
    fast = _fast_model_entry(dat_path)
    if fast is not None:
        return fast

    name = dat_path.name[: -len("_data.dat")]
    model_name, _, archi_from_name = name.rpartition("_")
    if not model_name:
        model_name, archi_from_name = name, ""

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_json = CACHE_DIR / (model_name + ".json")
    preview = CACHE_DIR / (model_name + ".png")
    mtime = dat_path.stat().st_mtime

    cached = None
    try:
        cached = json.loads(cache_json.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        cached = None
    # mtime 必须严格相等（以前留了 <1 秒容差：改完维度立刻回列表时，新 mtime 与旧缓存
    # 只差零点几秒 → 命中旧缓存 → 卡片上的 ae/e/d/mask 还是老的）。
    if (cached and cached.get("ver") == _ENTRY_VER
            and abs(float(cached.get("mtime", 0)) - mtime) < 1e-3 and preview.exists()):
        entry = dict(cached)
        entry.pop("mtime", None)
        entry["preview_url"] = "/api/models/" + model_name + "/preview.png"
        return entry

    try:
        dat, legacy = _read_dat_info(dat_path)
    except Exception:
        dat, legacy = {}, dict(_NO_LEGACY)

    opt = dat.get("options") or {}
    loss = dat.get("loss_history") or []
    spark = _spark(loss)

    ok_prev = _preview_png(dat, preview)

    weights = _weights_kind(dat_path.parent, model_name)
    dfm = dat_path.parent / (model_name + ".dfm")

    _archi2 = str(opt.get("archi", archi_from_name)).lower()
    entry = {
        "name": model_name,
        "archi": _archi2,
        "archi_parsed": _archi_parts(_archi2),
        "face_type_label": _FACE_LABELS.get(str(opt.get("face_type", "")), str(opt.get("face_type", ""))),
        "resolution": int(opt.get("resolution", 0) or 0),
        "face_type": str(opt.get("face_type", "")),
        "ae_dims": int(opt.get("ae_dims", 0) or 0),
        "e_dims": int(opt.get("e_dims", 0) or 0),
        "d_dims": int(opt.get("d_dims", 0) or 0),
        "mask_dims": int(opt.get("d_mask_dims", 0) or 0),
        "batch_size": int(opt.get("batch_size", 0) or 0),
        "bf16": str(opt.get("use_bf16", "False")) == "True",
        "optimizer": str(opt.get("optimizer", "")),
        # dat 里的 iter 才是真迭代数；loss_history 只是采样，早年被当成 iter 用，
        # 结果是 41k 次训练的模型在卡片上写着「3 次迭代」。
        "iter": int(dat.get("iter") or 0) or int(len(loss)),
        "spark": spark,
        "has_dfm": dfm.exists(),
        "weights": weights,
        "trained_at": int(dat_path.stat().st_mtime),
        "has_preview": bool(ok_prev),
        # TF 时代的 dat：有没有迁移、迁了几项、要不要转权重，界面据此在参数页顶部
        # 出一条非阻塞提示（新格式这里就是 detected=False，什么都不显示）
        "legacy": legacy,
    }

    try:
        payload = dict(entry)
        payload["mtime"] = mtime
        payload["ver"] = _ENTRY_VER
        cache_json.write_text(json.dumps(payload), encoding="utf-8", errors="replace")
    except Exception:
        pass

    entry["preview_url"] = "/api/models/" + model_name + "/preview.png" if ok_prev else None
    return entry
def _training_pid():
    lock = MODEL_DIR / ".train.lock"
    try:
        return int(lock.read_text(encoding="utf-8", errors="replace").strip())
    except Exception:
        return 0
# ============================================================
# GPU 探测 + 新建模型（"别让用户为任何选项焦虑"）
# ============================================================
# 4.1 自己的 python 没有 torch，所以显卡信息走 nvidia-smi（一次约 80ms）。
def _gpu_list():
    import shutil as _shutil
    import subprocess as _sp
    exe = _shutil.which("nvidia-smi") or r"C:\Windows\System32\nvidia-smi.exe"
    if not Path(exe).is_file():
        return []
    try:
        out = _sp.run([exe, "--query-gpu=index,name,memory.total,memory.free",
                       "--format=csv,noheader,nounits"],
                      capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=8,
                      creationflags=_NO_WINDOW).stdout
    except Exception:
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            gpus.append({"index": int(parts[0]), "name": parts[1],
                         "total_gb": round(int(parts[2]) / 1024.0, 1),
                         "free_gb": round(int(parts[3]) / 1024.0, 1)})
        except Exception:
            continue
    return gpus


def _engine_has_flag(flag: str) -> bool:
    """引擎的 main.py 认不认某个命令行开关。

    不是每个引擎版本都有 --cpu-only / --force-gpu-idxs（4.0 的 train 解析器是后来
    才加的）。不认的话 argparse 直接 "unrecognized arguments" 退出 —— 那就得在
    启动时明确告警，而不是让用户看着进程闪退还不知道为什么。
    """
    try:
        src = (_DFL_ROOT / "main.py").read_text(encoding="utf-8", errors="replace")
    except Exception:
        return False
    return flag in src


def _engine_supports_cpu_only() -> bool:
    """引擎的 train 子命令认不认 --cpu-only。"""
    return _engine_has_flag("--cpu-only")


# 档位表：数值不是拍的，是拿本机真实训练过的模型反推的
#   256 / df-ud   权重约 0.49GB（DFLitetest、model_004 都是这套配置跑起来的）
#   384 / liae-ud 权重约 2.04GB（384wf，300 万次迭代）
# 训练显存 ≈ 权重 × 4（参数 1 + 优化器状态 ms/vs 2 + 梯度 1）+ 激活
_PRESETS = {
    "fast":     {"label": "快",   "resolution": 256, "archi": "df-ud",
                 "ae_dims": 256, "e_dims": 64, "d_dims": 128, "d_mask_dims": 42,
                 "weights_gb": 0.49,
                 "note": "最快出结果，细节一般，适合先跑通"},
    "balanced": {"label": "均衡", "resolution": 384, "archi": "liae-ud",
                 "ae_dims": 352, "e_dims": 102, "d_dims": 102, "d_mask_dims": 32,
                 "weights_gb": 2.04,
                 "note": "画质和速度都能接受，长期训练推荐"},
    "quality":  {"label": "极致", "resolution": 512, "archi": "liae-ud",
                 "ae_dims": 352, "e_dims": 102, "d_dims": 102, "d_mask_dims": 32,
                 "weights_gb": 2.04,
                 "note": "最高分辨率，需要大显存，速度慢"},
}


def _recommend_for(free_gb: float):
    """按可用显存给一档配置 + batch。

    实测：8GB 的卡跑 256/df-ud/batch4 没问题；384/liae-ud 权重 2.04GB×4 ≈ 8.2GB，
    8GB 上放不下 —— 所以 384 只在 14GB 以上才推荐。
    """
    table = (("quality", 24.0, 8), ("quality", 20.0, 4),
             ("balanced", 14.0, 4), ("fast", 10.0, 8), ("fast", 6.0, 4))
    for key, min_gb, batch in table:
        if free_gb >= min_gb:
            p = dict(_PRESETS[key])
            p.update({"preset": key, "batch_size": batch,
                      "need_gb": round(p["weights_gb"] * 4 + 1.5, 1)})
            return p
    p = dict(_PRESETS["fast"])
    p.update({"preset": "fast", "batch_size": 2, "need_gb": round(0.49 * 4 + 1.5, 1)})
    return p


def _archi_spec():
    """借用 4.0 的 core/archi_names.py —— 架构/子分支/算子的合法性只有一份出处，
    4.1 不复制那几张表。core/__init__.py 是空的，import 很轻。"""
    import importlib
    import sys as _sys
    root = str(_DFL_ROOT)
    added = root not in _sys.path
    if added:
        _sys.path.insert(0, root)
    try:
        return importlib.import_module("core.archi_names")
    finally:
        if added:
            try:
                _sys.path.remove(root)
            except ValueError:
                pass


# 脸型：值 ↔ 中文。取值来自 4.0 Model_SAEHD 的 face_type 映射表
_FACE_TYPES = [
    {"v": "h", "label": "半脸（只要脸，不要额头下巴）"},
    {"v": "mf", "label": "中全脸"},
    {"v": "f", "label": "全脸（默认）"},
    {"v": "wf", "label": "整头（含额头和下巴，推荐）"},
    {"v": "head", "label": "头肩（要脖子和肩膀）"},
]


_FACE_LABELS = {f["v"]: f["label"] for f in _FACE_TYPES}


def _archi_parts(archi):
    """把 'df-udt-l' 拆成给界面看的字段（显示名 / 子分支 / 算子）。"""
    try:
        spec = _archi_spec()
        parsed = spec.parse_archi_string(archi)
        if parsed is None:
            return {"display": str(archi), "sub": "", "kernel": "", "lite": False}
        base, opts, mod = parsed
        lite = spec.archi_is_lite(mod)
        kernel = ""
        for lab, m, _d in spec.KERNEL_CHOICES:
            if m == (mod or ""):
                kernel = lab
                break
        feat = ""
        try:
            if mod and not lite and spec.is_feature_mod(mod):
                feat = str(mod)
        except Exception:
            feat = ""
        sub = ("-" + opts) if opts else ""
        if feat:
            sub += "-" + feat
        return {"display": ("DF" if base == "df" else "LIAE") + (" Lite" if lite else ""),
                "sub": sub,
                "kernel": kernel, "lite": bool(lite)}
    except Exception:
        return {"display": str(archi), "sub": "", "kernel": "", "lite": False}


# 规格表是静态的（来自 4.0 源码），探到一次就留着；显卡信息缓存 5 秒。
# 不缓存的话 /api/model_spec 第一次要 600ms —— 面板会"迟一拍"才出现。
_SPEC_CACHE = {"tables": None, "gpu": [], "gpu_at": 0.0}


def _spec_tables():
    if _SPEC_CACHE["tables"] is None:
        spec = _archi_spec()
        _SPEC_CACHE["tables"] = {
            "archi": [{"name": n, "base": b, "lite": bool(l),
                       "desc": spec.ARCHI_DESCRIPTIONS.get(n, "")}
                      for n, b, l in spec.ARCHI_CHOICES],
            "subarchi": [{"v": s, "desc": spec.SUBARCHI_DESCRIPTIONS.get(s, "")}
                         for s in spec.SUBARCHI_CHOICES],
            "kernel": [{"label": lab, "mod": mod, "desc": d} for lab, mod, d in spec.KERNEL_CHOICES],
            "default_kernel": spec.default_kernel_label(),
            "face_types": _FACE_TYPES,
            # 默认值必须落在前端的 step 网格上，否则每建一个模型就弹一次
            # 「部分参数超出范围，已自动调整」—— routes.py 的 _clean_options
            # 用 step=8 收敛，实测 DF 的 d_mask_dims 42→40、LIAE 的
            # e_dims/d_dims 102→104。直接把默认值定成收敛后的值，那个提示
            # 就只在用户真的填了越界数时才出现。
            "dims": {"ae_dims": 256, "e_dims": 64, "d_dims": 128, "d_mask_dims": 40},
            "dims_liae": {"ae_dims": 352, "e_dims": 104, "d_dims": 104, "d_mask_dims": 32},
            "limits": {"resolution": [64, 1536], "ae_dims": [64, 1024],
                       "e_dims": [16, 256], "d_dims": [16, 256], "d_mask_dims": [8, 128],
                       "batch_size": [1, 64]},
        }
    return _SPEC_CACHE["tables"]


def _gpu_cached(ttl=5.0):
    now = time.time()
    if not _SPEC_CACHE["gpu"] or (now - _SPEC_CACHE["gpu_at"]) > ttl:
        _SPEC_CACHE["gpu"] = _gpu_list()
        _SPEC_CACHE["gpu_at"] = now
    return _SPEC_CACHE["gpu"]






_BAD_NAME_CHARS = set('/\\:*?"<>|') | {chr(i) for i in range(32)}


def _safe_model_name(name: str) -> str:
    name = (name or "").strip()
    if not name or name in (".", ".."):
        raise HTTPException(400, "模型名不能为空")
    if len(name) > 64:
        raise HTTPException(400, "模型名太长（最多 64 个字）")
    if any(ch in _BAD_NAME_CHARS for ch in name) or ".." in name:
        raise HTTPException(400, '模型名不能包含 / \\ : * ? " < > | 或 ..')
    return name
def _find_model_preview(name: str):
    """按名字在模型目录里"查表"找预览图 —— 用户传的 name 只用来做等值比较，
    绝不允许参与拼路径。

    返回 (Path, media_type)；找不到返回 (None, None)。
    两道保险：名字必须和某个 *_data.dat 推导出的模型名完全相等；选中的文件
    resolve() 之后必须仍在模型目录（或缓存目录）之内，且不能是符号链接。
    """
    try:
        root = MODEL_DIR.resolve()
    except Exception:
        return None, None
    cache_root = CACHE_DIR.resolve() if CACHE_DIR.exists() else None
    try:
        dats = sorted(MODEL_DIR.glob("*_data.dat"))
    except Exception:
        return None, None
    for dat in dats:
        stem = dat.name[: -len("_data.dat")]
        model_name = stem.rpartition("_")[0] or stem
        if model_name != name:
            continue
        for cand, mime in ((MODEL_DIR / (stem + "_preview.jpg"), "image/jpeg"),
                           (CACHE_DIR / (model_name + ".png"), "image/png")):
            try:
                if not cand.is_file() or cand.is_symlink():
                    continue
                rp = cand.resolve()
            except Exception:
                continue
            if rp.parent != root and (cache_root is None or rp.parent != cache_root):
                continue
            return rp, mime
    return None, None
