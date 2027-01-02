"""\
SAEHD模型 - 完整PyTorch训练/推理实现

目标：在不简化功能的前提下，将原 TF/graph 版 SAEHD 训练逻辑迁移到 PyTorch eager。

特性覆盖（对齐原模型行为）：
- DF / LIAE 两种架构
- masked_training / eyes_mouth_prio / blur_out_mask
- lr_dropout / clipgrad / AdaBelief / RMSprop
- true_face_power (CodeDiscriminator)
- gan_power (UNetPatchDiscriminator)
- face_style_power / bg_style_power (style_loss)

注意：本实现依赖 samplelib 产出的 numpy NCHW 数据。
"""

import multiprocessing
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

# 分段计时开关：DFL_PROFILE=1 时每 50 步打一行 [PROF]，看数据生成和训练各占多少。
# 默认关 —— time.perf_counter 虽便宜，但每步两次读取也没必要常年挂着。
_PROF_ON = os.environ.get('DFL_PROFILE', '0').strip() in ('1', 'true', 'yes')

# 双尺度 DSSIM 合并开关：默认开，DFL_DSSIM_DUAL=0 回退成两次独立 dssim。
# 背景见 ops.dssim_dual() 的说明 —— sigma 固定 1.5 时 fs=35 和 fs=17 算的是同一个量。
# 固定判别器模块（懒加载，只在 fixed_d_*_power != 0 时真正用到）
import core.fixed_discriminator as nn_fd

_DSSIM_DUAL = os.environ.get('DFL_DSSIM_DUAL', '1').strip().lower() \
    not in ('0', 'false', 'no', 'off')

# src/dst 两支路是否拆成「前向A→backwardA→前向B→backwardB」。
#
# 原来一次前向把两条支路都算完再统一 backward，两条支路的激活只能同时活着：
# 峰值 = 支路A全部 + 支路B全部。拆开后峰值只剩一条（df-udt416 bs2 约 -0.5 GB，
# bs4 约 -1.0 GB），8GB 卡上能抬 bs。算的东西一模一样，时间≈0。
#
# 只在「无交叉 loss」的默认配置下生效：masked_training / edge=0 / vgg=0 /
# eyes_mouth 关 / face_style=0 / bg_style=0 / true_face=0 / GAN=0 / id=0 / 无偏色。
# 这些项都要两条支路同时在场的张量，硬拆会算错。其余配置自动走老路径。
_SPLIT_BRANCH = os.environ.get('DFL_SPLIT_BRANCH', '0').strip().lower() \
    not in ('0', 'false', 'no', 'off')

# src/dst 两条 dssim 链是否合并成一次 batched 调用（DFL_DSSIM_BATCH=0 可回退）。
# 合并后梯度逐位相同、loss 差 1e-7，节点数减半。回退路径保留供 A/B。
_DSSIM_BATCH = os.environ.get('DFL_DSSIM_BATCH', '1').strip().lower() \
    not in ('0', 'false', 'no', 'off')

# torch.profiler 开关：DFL_TORCH_PROF=<起始步>:<步数>，例如 60:4。
# 采完把最耗时的 kernel 打进日志 —— 定位「哪个算子吃了时间」，比 [PROF] 细两个量级。
_TPROF_SPEC = os.environ.get('DFL_TORCH_PROF', '').strip()
_TPROF_FROM = _TPROF_N = 0
if _TPROF_SPEC and ':' in _TPROF_SPEC:
    try:
        _a, _b = _TPROF_SPEC.split(':', 1)
        _TPROF_FROM = int(_a)
        _TPROF_N = max(1, int(_b))
    except Exception:
        _TPROF_FROM = _TPROF_N = 0
_TPROF = {'iter': 0, 'prof': None}
import torch.utils.checkpoint
from torchvision import models


# ── 身份损失（实验用，DFL_ID_LOSS_W 控制，默认 0 = 完全关）────────────────
# 动机：df 架构训练时只保证 decoder_src(src_code)=src、decoder_dst(dst_code)=dst，
# 而**换脸用的 decoder_src(dst_code) 从来没被任何 loss 约束过** —— 它的泛化全靠
# inter 把两个 code 放进同一个空间。所以给「换脸输出」加一个身份约束，理论上能直接
# 压 identity leak。这里用 ArcFace 当尺子。
_ID_LOSS_W = float(os.environ.get("DFL_ID_LOSS_W", "0") or 0.0)
# 只对哪条路径加 ID：
#   both  = 重建 pred_src_src + 换脸 pred_src_dst（默认）
#   recon = 只对重建项加（不碰换脸路径，也不多跑一次 decoder 前向）
# ★ 默认 recon，不是 both。
#
#   both 会额外把 `pred_src_dst` 也拿去和 `target_src` 比身份，但这两个张量的
#   **姿态/角度/表情本来就不一样**（pred_src_dst = dst 的姿态 + src 的脸，
#   target_src = src 的姿态 + src 的脸，这是 DF 架构的设计）。
#
#   于是 `1 - cos` 里混着「角度差」和「身份差」两种成分。梯度会去压角度差，
#   而角度由输入 code 决定 —— decoder 只能靠**忽略 code 里的角度信息**来降低 loss，
#   最终输出趋向一个固定的正脸姿态。实测 across（不同输入间的输出差异，真实脸约 24）
#   从 7.7 掉到 0.4，即完全塌陷。详见 docs/42-ID-LOSS.md 的 B/C 组。
#
#   recon 只约束 `pred_src_src` vs `target_src`（同源同姿态），1-cos 里只有身份差，
#   0.15 权重下 across 6.2，可用。
#
#   要用 both 的话必须显式设 DFL_ID_LOSS_MODE=both，并接受塌陷风险。
_ID_LOSS_MODE = (os.environ.get("DFL_ID_LOSS_MODE", "recon") or "recon").strip().lower()
_ID_LOSS_SWAP = _ID_LOSS_MODE not in ("recon", "src", "src_only")
_ARC_CACHE = {}


def _arc_face(device):
    """可微的 ArcFace（MobileFaceNet, w600k_mbf）。

    onnxruntime 不能反传梯度，所以用 onnx2torch 把 weights/arcface_mbf.onnx 转成
    torch 模块。实测与 ORT 逐位一致（cos=1.000000、max|Δ|=0.000000、8 张真实对齐脸），
    权重冻结 + eval + float32（训练是 bf16 混合精度，进这里之前会先 .float()）。
    """
    key = str(device)
    hit = _ARC_CACHE.get(key)
    if hit is not None:
        return hit
    import onnx
    import onnx2torch
    from onnx import shape_inference

    repo = Path(__file__).resolve().parents[4]
    cands = [repo / "weights" / "arcface_mbf.onnx"]
    try:
        from core.leras import nn as _nn
        _r = getattr(getattr(_nn, "getCurrentDeviceConfig", lambda: None)(), "root", None)
        if _r:
            cands.append(Path(str(_r)) / "weights" / "arcface_mbf.onnx")
    except Exception:
        pass
    path = next((p for p in cands if p.is_file()), None)
    if path is None:
        raise FileNotFoundError("找不到 arcface_mbf.onnx（找过：%s）" % [str(c) for c in cands])

    proto = onnx.load(str(path))
    try:
        proto = shape_inference.infer_shapes(proto)
    except Exception:
        pass
    # 必须传 ModelProto：传路径时 onnx2torch 会把 shape-inference 结果写进**当前目录**的
    # 临时文件，Windows 上会 PermissionError（实测）
    m = onnx2torch.convert(proto)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    m = m.to(device)
    _ARC_CACHE[key] = m
    return m

try:
    import torch_xla
    import torch_xla.core.xla_model as xm
    _XLA_AVAILABLE = True
except ImportError:
    _XLA_AVAILABLE = False

from core.interact import interact as io
from core import precision
from core.leras import nn
from core.leras import module_loader
from core.leras.archis.archi_parse import parse_archi_string, build_archi_classes, archi_is_lite
from facelib import FaceType
from models import ModelBase
from samplelib import SampleGeneratorFace, SampleProcessor, SampleLoaderV4, SampleGeneratorV2


# ── VGG 感知损失特征提取器 ──────────────────────────────

class VGGFeatureExtractor(torch.nn.Module):
    """VGG16 特征提取器（固定权重，不训练）。
    从 FaceRestoreLite 移植，用于 SAEHD 感知损失。
    """
    def __init__(self, layer_ids=(3, 8, 13, 19)):
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        features = vgg.features
        self.layers = torch.nn.ModuleList([features[:i+1] for i in layer_ids])
        # ImageNet 归一化参数
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, x):
        # x 在 [-1, 1] → [0, 1] → ImageNet 归一化
        x = (x + 1) / 2
        x = (x - self.mean) / self.std
        return [layer(x) for layer in self.layers]  # 每个从原始输入重新跑


class SAEHDModel(ModelBase):
    # --- options ---
    def on_initialize_options(self):
        # 基本沿用原版选项逻辑
        device_config = nn.getCurrentDeviceConfig()

        lowest_vram = 2
        if len(device_config.devices) != 0:
            lowest_vram = device_config.devices.get_worst_device().total_mem_gb

        suggest_batch_size = 8 if lowest_vram >= 4 else 4

        min_res = 64
        max_res = 640

        default_resolution = self.options['resolution'] = self.load_or_def_option('resolution', 128)
        default_face_type = self.options['face_type'] = self.load_or_def_option('face_type', 'f')
        default_models_opt_on_gpu = self.options['models_opt_on_gpu'] = self.load_or_def_option('models_opt_on_gpu', True)

        default_archi = self.options['archi'] = self.load_or_def_option('archi', 'liae-ud')

        default_ae_dims = self.options['ae_dims'] = self.load_or_def_option('ae_dims', 256)
        default_e_dims = self.options['e_dims'] = self.load_or_def_option('e_dims', 64)
        default_d_dims = self.options['d_dims'] = self.options.get('d_dims', None)
        default_d_mask_dims = self.options['d_mask_dims'] = self.options.get('d_mask_dims', None)

        default_masked_training = self.options['masked_training'] = self.load_or_def_option('masked_training', True)
        default_eyes_mouth_prio = self.options['eyes_mouth_prio'] = self.load_or_def_option('eyes_mouth_prio', False)
        # 嘴眼区域范围系数（眼睛 / 嘴巴**分开调**）：1.0 = 原始；>1 膨胀；<1 腐蚀
        default_eyes_scale = self.options['eyes_scale'] = self.load_or_def_option('eyes_scale', 1.0)
        default_mouth_scale = self.options['mouth_scale'] = self.load_or_def_option('mouth_scale', 1.0)
        default_uniform_yaw = self.options['uniform_yaw'] = self.load_or_def_option('uniform_yaw', False)
        default_blur_out_mask = self.options['blur_out_mask'] = self.load_or_def_option('blur_out_mask', False)

        # 向后兼容：新版 optimizer 优先，次选旧版 adabelief
        default_optimizer = self.load_or_def_option('optimizer', None)
        if default_optimizer is None:
            old_adabelief = self.load_or_def_option('adabelief', None)
            if old_adabelief is not None:
                default_optimizer = 'adabelief' if old_adabelief else 'adam'
            else:
                default_optimizer = 'adabelief'
        else:
            # 清理旧版 adabelief 残留，避免下一次加载时旧值抢优先权
            self.options.pop('adabelief', None)
        self.options['optimizer'] = default_optimizer

        default_random_warp = self.options['random_warp'] = self.load_or_def_option('random_warp', True)
        default_random_hsv_power = self.options['random_hsv_power'] = self.load_or_def_option('random_hsv_power', 0.0)
        # 扭曲之前的两个独立随机增强（互不影响，也不受 random_warp 影响）
        default_random_occlusion = self.options['random_occlusion'] = self.load_or_def_option('random_occlusion', False)
        default_random_noise = self.options['random_noise'] = self.load_or_def_option('random_noise', False)
        # 随机偏色：强度 + 算法（算法 = none 时整个功能关闭）
        default_random_color_power = self.options['random_color_power'] = self.load_or_def_option('random_color_power', 0.0)
        default_random_color_alg = self.options['random_color_alg'] = self.load_or_def_option('random_color_alg', 'none')
        # 边缘强化：把 pred 用模型自己的遮罩 overlay 合成回原图，再与原图算 loss（0 = 关闭）
        default_edge_enhance_power = self.options['edge_enhance_power'] = self.load_or_def_option('edge_enhance_power', 0.0)
        # 合并预览的调色算法：独立于「颜色模式」(ct_mode)，避免为了看预览而改掉训练用的色彩迁移
        default_preview_grade_alg = self.options['preview_grade_alg'] = self.load_or_def_option('preview_grade_alg', 'same')
        default_true_face_power = self.options['true_face_power'] = self.load_or_def_option('true_face_power', 0.0)
        default_face_style_power = self.options['face_style_power'] = self.load_or_def_option('face_style_power', 0.0)
        default_bg_style_power = self.options['bg_style_power'] = self.load_or_def_option('bg_style_power', 0.0)
        default_vgg_perceptual_power = self.options['vgg_perceptual_power'] = self.load_or_def_option('vgg_perceptual_power', 0.0)
        default_ct_mode = self.options['ct_mode'] = self.load_or_def_option('ct_mode', 'none')
        default_clipgrad = self.options['clipgrad'] = self.load_or_def_option('clipgrad', False)
        # LR warmup 步数（0 = 关闭）。和 lr_cos 一样只是个数字：真正乘到 lr 上的地方在
        # 优化器 _get_lr_value()，这里只负责存档与传参。
        try:
            _lr_warmup_steps = int(self.load_or_def_option('lr_warmup_steps', 0) or 0)
        except (TypeError, ValueError):
            _lr_warmup_steps = 0
        default_lr_warmup_steps = self.options['lr_warmup_steps'] = max(0, _lr_warmup_steps)
        # 训练日志 CSV：默认关闭；开了才在模型目录多出一个 <模型名>_train_log.csv。
        _wtl = self.load_or_def_option('write_train_log', False)
        if isinstance(_wtl, str):
            _wtl = _wtl.strip().lower() in ('1', 'y', 'yes', 'true', 'on')
        default_write_train_log = self.options['write_train_log'] = bool(_wtl)
        # NaN 梯度保护：默认关（每步扫一遍梯度约 -4% it/s，实测 6.40 → 6.11）
        _ng = self.load_or_def_option('nan_guard', False)
        if isinstance(_ng, str):
            _ng = _ng.strip().lower() in ('1', 'y', 'yes', 'true', 'on')
        default_nan_guard = self.options['nan_guard'] = bool(_ng)
        default_pretrain = self.options['pretrain'] = self.load_or_def_option('pretrain', False)

        # 预训练转正时是否重置 inter（DF 的 inter / LIAE 的 inter_AB+inter_B）。
        # 上游的做法是重置：预训练把 warp 强制关掉、src/dst 用同一份多身份集，
        # inter 学到的是「那套分布的 code 标定」，直接拿来正式训练会和 encoder/decoder
        # 互相拉扯。重置前会把原权重备份成 *.pretrain-backup.pth。
        _pri = self.load_or_def_option('pretrain_reset_inter', True)
        if isinstance(_pri, str):
            _pri = _pri.strip().lower() in ('1', 'y', 'yes', 'true', 'on')
        default_pretrain_reset_inter = self.options['pretrain_reset_inter'] = bool(_pri)

        # Freeze layer options
        default_freeze_encoder = self.options['freeze_encoder'] = self.load_or_def_option('freeze_encoder', False)
        # ★ DF 架构下 random_warp 关闭时**自动冻结 inter**：
        #
        # inter 这一层负责 «src 特征 → dst 特征» 的转换。warp 关掉之后，src 和 dst
        # 的输入已经是同一套几何，这个转换没有可学的东西，继续训练只会让 51.9M
        # 参数（dense1 34.6M + dense2 17.3M，DF-UDT416 实测）白吃反向和优化器算力。
        #
        # 冻结后：反向不算这部分梯度、AdaBelief 也不在那上面做逐元素更新 ——
        # 按 inter 占全模型参数的比例，反向那一段大约省 1/3。
        #
        # 开关：freeze_inter_when_no_warp（默认 True）。设 False 就回到「只看
        # freeze_inter 显式值」的旧行为。LIAE 有自己那套（freeze_inter_AB），不动。
        _warp_off = not bool(self.options.get('random_warp', False))
        _auto_frz = _warp_off and bool(self.options.get('freeze_inter_when_no_warp', True))
        if _auto_frz and 'df' in str(self.options.get('archi', 'df') or 'df').lower():
            io.log_info('[优化] random_warp 关闭 → 自动冻结 inter（省约 1/3 反向与优化器开销）')
        default_freeze_inter = self.options['freeze_inter'] = self.load_or_def_option('freeze_inter', _auto_frz)
        default_freeze_inter_AB = self.options['freeze_inter_AB'] = self.load_or_def_option('freeze_inter_AB', False)
        default_freeze_inter_B = self.options['freeze_inter_B'] = self.load_or_def_option('freeze_inter_B', False)
        default_freeze_decoder_mask = self.options['freeze_decoder_mask'] = self.load_or_def_option('freeze_decoder_mask', False)
        default_freeze_decoder_dst = self.options['freeze_decoder_dst'] = self.load_or_def_option('freeze_decoder_dst', False)  # 仅 DF 架构生效

        # 预训练单解码器支路（仅 DF + pretrain 生效）：预训练只训练 src 支路
        # （encoder + inter + decoder_src），保存时把权重同步给 decoder_dst。
        # 因预训练两条支路读取同一份多身份数据集（见 on_initialize 的
        # training_data_{src,dst}_path），与"训练 dst 支路再复制给 src"完全等价；
        # 收益：省掉一条支路的前向/反向 + 其优化器状态，可开更大 batch。
        default_pretrain_single_decoder = self.options['pretrain_single_decoder'] = self.load_or_def_option('pretrain_single_decoder', False)

        ask_override = self.ask_override()
        if self.is_first_run() or ask_override:
            self.ask_write_preview_history()
            self.ask_target_iter()
            self.ask_random_src_flip()
            self.ask_random_dst_flip()
            self.ask_batch_size(suggest_batch_size)
            self.ask_backup_interval()
            self.ask_max_backups()
            self.ask_crash_threshold()

        if self.is_first_run():
            resolution = io.input_int(
                '分辨率',
                default_resolution,
                add_info='64-640',
                help_message='更高分辨率需要更多显存和训练时间。该值会自动调整为 16 的倍数（以及 -d 架构需要的 32 的倍数）。',
            )
            resolution = np.clip((resolution // 16) * 16, min_res, max_res)
            self.options['resolution'] = resolution

            self.options['face_type'] = io.input_str(
                '人脸类型',
                default_face_type,
                ['h', 'mf', 'f', 'wf', 'head'],
                help_message=(
                    "Half / mid face / full face / whole face / head。"
                    "Half 分辨率更高但覆盖脸颊更少；Mid 比 Half 宽约 30%。"
                    "Whole face 覆盖含额头的整张脸；Head 覆盖整头，但需要 src/dst faceset 都有 XSeg。"
                ),
            ).lower()

            while True:
                archi = io.input_str(
                    'AE 架构',
                    default_archi,
                    help_message=(
                        "\n"  # keep formatting
                        "'df' 更偏向保留身份特征。\n"
                        "'liae' 可缓解脸型差异过大的问题。\n"
                        "'-u' 提升相似度。\n"
                        "'-d'（实验性）在相同计算成本下将分辨率翻倍。\n"
                        "示例：df、liae、df-d、df-ud、liae-ud ...\n"
                    ),
                ).lower()

                _parsed_loop = parse_archi_string(archi)
                if _parsed_loop is None:
                    continue
                archi_type, archi_opts, _mod_loop = _parsed_loop
                if archi_type not in ['df', 'liae']:
                    continue
                if archi_opts is not None:
                    if len(archi_opts) == 0:
                        continue
                    if len([1 for opt in archi_opts if opt not in ['u', 'd', 't', 'c']]) != 0:
                        continue
                    if 'd' in archi_opts:
                        self.options['resolution'] = np.clip((self.options['resolution'] // 32) * 32, min_res, max_res)

                self.options['archi'] = archi
                break

        default_d_dims = self.options['d_dims'] = self.load_or_def_option('d_dims', 64)

        default_d_mask_dims = default_d_dims // 3
        default_d_mask_dims += default_d_mask_dims % 2
        self.options['d_mask_dims'] = self.load_or_def_option('d_mask_dims', default_d_mask_dims)

        if self.is_first_run():
            self.options['ae_dims'] = int(
                np.clip(
                    io.input_int(
                        '自编码器维度（AE dims）',
                        default_ae_dims,
                        add_info='32-1024',
                        help_message=(
                            '所有人脸信息会被压缩到 AE dims 中。如果维度不足，细节可能丢失。'
                            '维度越大越好，但更占显存。'
                        ),
                    ),
                    32,
                    1024,
                )
            )

            e_dims = int(
                np.clip(
                    io.input_int(
                        '编码器维度（E dims）',
                        default_e_dims,
                        add_info='16-256',
                        help_message='维度越大越容易学习更多面部特征并获得更锐利的结果，但更占显存。',
                    ),
                    16,
                    256,
                )
            )
            self.options['e_dims'] = e_dims + e_dims % 2

            d_dims = int(
                np.clip(
                    io.input_int(
                        '解码器维度（D dims）',
                        default_d_dims,
                        add_info='16-256',
                        help_message='维度越大越容易学习更多面部特征并获得更锐利的结果，但更占显存。',
                    ),
                    16,
                    256,
                )
            )
            self.options['d_dims'] = d_dims + d_dims % 2

            d_mask_dims = int(
                np.clip(
                    io.input_int(
                        '解码器 Mask 维度（D mask dims）',
                        self.options['d_mask_dims'],
                        add_info='16-256',
                        help_message='通常 mask 维度 = 解码器维度 / 3。增大该值可提升 mask 质量。',
                    ),
                    16,
                    256,
                )
            )
            self.options['d_mask_dims'] = d_mask_dims + d_mask_dims % 2

        if self.is_first_run() or ask_override:
            if self.options['face_type'] in ('wf', 'head'):
                self.options['masked_training'] = io.input_bool(
                    '启用 Masked training',
                    default_masked_training,
                    help_message=(
                        "仅适用于 'whole_face' 或 'head'。"
                        '启用后会将训练区域裁剪到 full_face mask 或 XSeg mask。'
                    ),
                )

            self.options['eyes_mouth_prio'] = io.input_bool(
                '眼睛与嘴巴优先（Eyes and mouth priority）',
                default_eyes_mouth_prio,
                help_message='有助于修复眼睛/嘴巴问题并提升牙齿细节。',
            )
            self.options['uniform_yaw'] = io.input_bool(
                '样本 yaw 均匀分布',
                default_uniform_yaw,
                help_message='当 faceset 侧脸样本较少导致侧脸模糊时，该选项有帮助。',
            )
            self.options['blur_out_mask'] = io.input_bool(
                '模糊 Mask 外围',
                default_blur_out_mask,
                help_message='对训练样本的人脸 mask 外侧邻近区域进行模糊处理。需要 xseg/full mask。',
            )

        default_gan_power = self.options['gan_power'] = self.load_or_def_option('gan_power', 0.0)
        default_gan_patch_size = self.options['gan_patch_size'] = self.load_or_def_option('gan_patch_size', self.options['resolution'] // 8)
        default_gan_dims = self.options['gan_dims'] = self.load_or_def_option('gan_dims', 16)

        if self.is_first_run() or ask_override:
            # 注意：这个开关在 PyTorch 版里【只记录、不生效】——优化器状态永远在显卡上
            # （torch.zeros_like(p, device=p.device)）。TF 版原本可以用它把优化器放到
            # CPU 省显存，但移植后没实现，也不打算实现：状态放内存条等于每一步 PCIe
            # 往返 2× 参数量，速度会掉到不可用。详见 core/leras/optimizers/AdaBelief.py 顶部。
            self.options['models_opt_on_gpu'] = io.input_bool(
                '将模型与优化器放在 GPU',
                default_models_opt_on_gpu,
                help_message='（PyTorch 版无效，仅记录）优化器状态始终在 GPU 上。',
            )

            self.options['optimizer'] = io.input_str(
                '优化器选项（adam / adabelief / lion）',
                default_optimizer,
                ['adam', 'adabelief', 'lion'],
                help_message='adam - 标准 Adam，省显存。adabelief - AdaBelief，精度/泛化更好但更费显存。lion - Google 2023，适合大模型，省显存。',
            )

            self.ask_lr()

            self.ask_lr_scheduler()

            self.ask_lr_plateau()

            self.ask_lr_warmup()

            self.options['random_warp'] = io.input_bool(
                '启用样本随机形变（random warp）',
                default_random_warp,
                help_message='随机形变有助于泛化表情；后期可关闭以获得更锐利的结果。',
            )

            self.options['random_occlusion'] = io.input_bool(
                '启用随机遮挡（random occlusion）',
                default_random_occlusion,
                help_message='在画面上随机添加数量和大小都不固定的黑色方块（作用于随机扭曲之前），'
                             '目的是让模型学会从被遮挡处重建人脸。与其它增强互不影响。',
            )

            self.options['random_noise'] = io.input_bool(
                '启用随机噪点（random noise）',
                default_random_noise,
                help_message='加入随机噪点与轻微偏色（作用于随机扭曲和随机遮挡之前），'
                             '目的是让模型即使输入噪点明显也不重建出偏色的人脸。与其它增强互不影响。',
            )

            self.options['random_color_power'] = float(np.clip(
                io.input_number(
                    '随机偏色强度（0 = 关闭）',
                    default_random_color_power,
                    help_message='给画面加异色光照：A -> 偏色得 C，其他增强再作用于 C 得 W；'
                                 '喂 W，loss 比较 CT(pred,C) 与 C。0 为关闭。',
                ), 0.0, 1.0))

            self.options['random_color_alg'] = io.input_str(
                '随机偏色算法（loss 侧色彩迁移方法）',
                default_random_color_alg,
                ['none', 'rct', 'mt', 'lct', 'direct'],
                help_message='偏色只作用于输入项，重建目标始终是原图 A。'
                             'none = 整个功能关闭；'
                             'direct = loss 不做色彩迁移 -> 强制模型输出正常光照；'
                             'rct / lct = loss 里先把 pred 的色彩迁移到目标 A 再做比较（色彩中性化，不强迫光照）。',
            ).strip().lower()

            self.options['edge_enhance_power'] = float(np.clip(
                io.input_number(
                    '边缘强化强度（0 = 关闭）',
                    default_edge_enhance_power,
                    help_message='把 pred 用模型自己的遮罩 overlay 合成回原图，再与原图算 loss。'
                                 '专门惩罚过渡带（0<mask<1）的颜色差，用于消除合成后人脸边缘的硬边。0 为关闭。',
                ), 0.0, 20.0))

            self.options['preview_grade_alg'] = io.input_str(
                '合并预览调色算法（独立于颜色模式）',
                default_preview_grade_alg,
                ['same', 'none', 'rct', 'mt', 'lct', 'mkl', 'idt', 'sot', 'lut'],
                help_message='「合并预览」那一行第 5 列用哪种算法调色。'
                             'same = 跟随颜色模式(ct_mode)；none = 不调色；'
                             'rct/lct/mkl/idt/sot/lut = 指定算法（lut 为拟合式 3D LUT）。'
                             '这只是一项预览设置，不影响训练，也不影响真正的合成。',
            ).strip().lower()

            self.options['random_hsv_power'] = float(
                np.clip(
                    io.input_number(
                        '随机色相/饱和度/亮度强度',
                        default_random_hsv_power,
                        add_info='0.0 .. 0.3',
                        help_message='对 src 输入做随机 HSV 偏移以稳定颜色扰动。常用值 0.05。',
                    ),
                    0.0,
                    0.3,
                )
            )

            self.options['gan_power'] = float(
                np.clip(
                    io.input_number(
                        'GAN 强度（GAN power）',
                        default_gan_power,
                        add_info='0.0 .. 5.0',
                        help_message='仅建议在人脸已足够清晰时开启（random_warp 关闭）。常用值 0.1。',
                    ),
                    0.0,
                    5.0,
                )
            )

            if self.options['gan_power'] != 0.0:
                self.options['gan_patch_size'] = int(
                    np.clip(
                        io.input_int(
                            'GAN patch 大小',
                            default_gan_patch_size,
                            add_info='3-640',
                            help_message='常用值为 分辨率/8。',
                        ),
                        3,
                        640,
                    )
                )

                self.options['gan_dims'] = int(
                    np.clip(
                        io.input_int(
                            'GAN 维度（GAN dims）',
                            default_gan_dims,
                            add_info='4-512',
                            help_message='常用值 16。',
                        ),
                        4,
                        512,
                    )
                )

            if 'df' in self.options['archi']:
                self.options['true_face_power'] = float(
                    np.clip(
                        io.input_number(
                            "'True face' 强度",
                            default_true_face_power,
                            add_info='0.0000 .. 1.0',
                            help_message='实验性选项。常用值 0.01。',
                        ),
                        0.0,
                        1.0,
                    )
                )
            else:
                self.options['true_face_power'] = 0.0

            self.options['face_style_power'] = float(
                np.clip(
                    io.input_number(
                        '人脸风格强度（face style）',
                        default_face_style_power,
                        add_info='0.0..100.0',
                        help_message='建议在约 10k+ 迭代后再开启；从 0.001 起逐步增加。开启会增加模型崩溃风险。',
                    ),
                    0.0,
                    100.0,
                )
            )

            self.options['bg_style_power'] = float(
                np.clip(
                    io.input_number(
                        '背景风格强度（bg style）',
                        default_bg_style_power,
                        add_info='0.0..100.0',
                        help_message='仅在具备良好 xseg/full mask 时建议开启；常用值 2.0。',
                    ),
                    0.0,
                    100.0,
                )
            )

            self.options['vgg_perceptual_power'] = float(
                np.clip(
                    io.input_number(
                        'VGG 感知损失强度（vgg perceptual）',
                        default_vgg_perceptual_power,
                        add_info='0.0..100.0',
                        help_message='VGG16 特征 L1 损失，提升自然纹理。50=与重建损失各半；0=关闭。',
                    ),
                    0.0,
                    100.0,
                )
            )

            self.options['ct_mode'] = io.input_str(
                'src faceset 的颜色迁移模式',
                default_ct_mode,
                ['none', 'rct', 'lct', 'mkl', 'idt', 'sot'],
                help_message='将 src 样本的颜色分布调整得更接近 dst。',
            )

            self.options['clipgrad'] = io.input_bool(
                '启用梯度裁剪（clipgrad）',
                default_clipgrad,
                help_message='梯度裁剪可降低模型崩溃概率，但会牺牲训练速度。',
            )

            self.options['pretrain'] = io.input_bool(
                '启用预训练（先跑预训练，再转正训练）',
                default_pretrain,
                help_message='预训练时 src / dst 都使用 pretraining 数据集（多身份人脸集），'
                             '目的是让编码器先学会通用人脸特征。非常耗时耗力，'
                             '通常直接用现成的预训练模型即可。',
            )
            if self.options['pretrain']:
                self.options['pretrain_single_decoder'] = io.input_bool(
                    '预训练只训练单条解码器支路（省显存/算力，可开更大 batch）',
                    default_pretrain_single_decoder,
                    help_message='只跑 src 支路（encoder + inter + decoder_src），'
                                 '保存时把权重同步给 decoder_dst。两条支路预训练同分布，'
                                 '效果与双支路一致，但省掉一条支路的前向/反向与优化器状态。'
                                 '仅 DF 架构生效。',
                )

            self.ask_gradient_checkpointing()

            self.ask_write_train_log()

        # 预训练集只在**训练**时需要：转换 / 导出 dfm / 合成 都是拿存档跑前向，
        # 根本没有数据集这回事。以前这里不看 is_training，只要 .dat 里 pretrain=True
        # 就一路走到下面的 raise —— 拿预训练底丹转权重时模型能加载、四个模块都能建，
        # 却在「预训练集未定义」上炸掉，界面上就是 encoder/inter/decoder_src 全「待转换」、
        # 只有 decoder_dst 标红（错行归到了最后一行上）。和 XSeg / XSegLite / PIA
        # 的写法对齐：它们都带 is_exporting / is_training 保护。
        if self.options['pretrain'] and self.is_training:
            # 预训练集解析：
            #   1) 默认值 = dst 训练集（GUI 无该选项时的默认行为）；
            #      CLI 可用 --pretraining-data-dir 覆盖。
            #   2) 不限制格式：既支持「含 faceset.pak 的打包目录」，也支持
            #      「散装 DFLJPG 对齐人脸目录」—— 由 SampleLoader / SampleLoaderV4
            #      自动识别；若直接指到 faceset.pak 文件本身，自动改用其所在目录。
            if self.get_pretraining_data_path() is None:
                _default_pt = getattr(self, 'training_data_dst_path', None) if self.is_training else None
                if _default_pt is not None:
                    self.pretraining_data_path = _default_pt
                    io.log_info('[预训练] 未指定预训练集，默认使用 dst 训练集：%s' % _default_pt)

            _pt = self.get_pretraining_data_path()
            if _pt is not None and Path(_pt).suffix.lower() == '.pak':
                # 容忍直接把 faceset.pak 文件当预训练集传入
                self.pretraining_data_path = Path(_pt).parent
                io.log_info('[预训练] 预训练集指向 pak 文件，已改用其所在目录：%s'
                            % self.pretraining_data_path)

            if self.get_pretraining_data_path() is None:
                raise Exception('未定义 pretraining_data_path')

            io.log_info('[预训练] 预训练集支持「含 faceset.pak 的打包目录」或「散装 DFLJPG 人脸目录」，不做格式限制。')
            io.log_info('[预训练] 提示：预训练理想上使用多身份人脸集；用 dst 单一身份也能跑，但收益会打折。')

        # ★ 默认 True。
        #
        # 这个选项是后加的，早先建的模型 dat 里**根本没有这个键** → load_or_def_option
        # 取默认 False → 一直跑老的 SampleGeneratorFace。实测差距是量级的：
        #
        #   老 SampleGeneratorFace   52.3 ms/样本  → bs12 每批 628 ms（CPU 侧）
        #   V2 快速生成器            12.3 ms/样本  → bs12 每批 148 ms
        #
        # 而且老路径每步还有 66.5 MB 的 batch 要走 pickle，其中 loads 30 ms 是落在
        # **训练线程**上的（SubprocessGenerator.__next__），另外它要起 32 个预取进程
        # （cpu_count//2 × 2 侧）抢核。
        #
        # 所以 416df-udt / bs12 那 1000 ms vs 550 ms 的差距，最大一块就在这里。
        # 回退：DFL_FAST_GENERATOR=0。
        _fg_env = str(__import__('os').environ.get('DFL_FAST_GENERATOR', '')).strip().lower()
        _fg_def = False if _fg_env in ('0', 'false', 'no', 'off') else True
        default_fast_gen = self.load_or_def_option('use_fast_generator', _fg_def)
        if self.is_first_run() or ask_override:
            self.options['use_fast_generator'] = io.input_bool(
                '启用快速生成器（V4/V2）',
                default_fast_gen,
                help_message='多进程预取加载器。默认开启；关掉会退回老的单进程采样器（慢 4 倍）。',
            )
        # 老 dat 里没有这个键时也要落到默认值上，否则前面的 options 里依然缺
        if 'use_fast_generator' not in self.options:
            self.options['use_fast_generator'] = _fg_def

        default_use_bf16 = self.load_or_def_option('use_bf16', True)
        if self.is_first_run() or ask_override:
            self.options['use_bf16'] = io.input_bool(
                '启用 BF16 混合精度训练',
                default_use_bf16,
                help_message='在支持 BF16 的 GPU（Ampere+）上可节省显存并加速训练。权重仍为 FP32。',
            )

        # ★ 精度档位：fp32 / bf16 / fp16 / fp8（见 core/precision.py）。
        #   隐藏选项（不弹交互），老模型没有这个键就从 use_bf16 迁移过来：
        #     use_bf16=True  -> bf16
        #     use_bf16=False -> fp32
        #   这样 4.1 之前建的模型行为完全不变。
        _saved_prec = self.options.get('precision', None)
        if _saved_prec is None:
            _saved_prec = 'bf16' if bool(self.options.get('use_bf16', True)) else 'fp32'
        self.options['precision'] = precision.normalize(_saved_prec)

        # --- eager_mode (XLA compilation, 隐藏选项仅限开发者手动启用) ---
        self.options['eager_mode'] = self.load_or_def_option('eager_mode', False)

        self.gan_model_changed = (default_gan_patch_size != self.options['gan_patch_size']) or (default_gan_dims != self.options['gan_dims'])
        self.pretrain_just_disabled = (default_pretrain is True and self.options['pretrain'] is False)
        self.pretrain_reset_inter = bool(self.options.get('pretrain_reset_inter', True))

    # --- helpers ---
    def _select_device(self):
        # eager_mode: 强制使用 XLA 设备
        if self.options.get('eager_mode', False):
            if not _XLA_AVAILABLE:
                raise RuntimeError(
                    'eager_mode=True 但 torch_xla 未安装。'
                    '请执行: pip install torch-xla  (仅 Linux TPU 环境可用)'
                )
            return xm.xla_device()
        # Follow leras nn.initialize() decision to keep weights/inputs consistent.
        if getattr(nn, 'device', None) is not None:
            return nn.device
        device_config = nn.getCurrentDeviceConfig()
        devices = device_config.devices
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        if len(devices) > 0 and torch.cuda.is_available():
            return torch.device('cuda:0')
        return torch.device('cpu')

    def _np_to_torch(self, x):
        if isinstance(x, torch.Tensor):
            return x
        t = torch.from_numpy(x).float()
        # ★ 显式 pin + non_blocking，别让 .to() 内部临时建 staging buffer。
        #
        # 一次训练步要搬 8 个张量（warped/target/mask src+dst）。512² batch 8 大约
        # 8 × 8 × 3 × 512 × 512 × 4 ≈ 200 MB/步 —— PCIe 3.0 下同步拷贝约 18 ms，
        # 相对 100~150 ms 的步耗时是两位数百分比。
        #
        # 非 pinned 的 CPU 张量直接 .to(cuda) 时，PyTorch 内部本来就会先拷进一个
        # 临时 pinned staging buffer 再发 H2D —— 所以这里 pin_memory() 不是
        # 「多一次拷贝」，只是把那次拷贝提到前面来、并让 non_blocking 真正生效。
        # 关掉：DFL_ASYNC_H2D=0。
        if (self.device.type == 'cuda'
                and self.options.get('async_h2d', True)):
            try:
                t = t.pin_memory().to(self.device, non_blocking=True)
            except Exception:
                t = t.to(self.device)      # pinned 内存分配失败（少见）就退回同步
        else:
            t = t.to(self.device)
        # 模型用 channels_last 时输入也必须跟着，否则第一层卷积要现场转一次布局，
        # 反而比不用 NHWC 更慢。只对 4D (N,C,H,W) 生效。
        if (bool(self.options.get("channels_last", False)) and t.dim() == 4
                and self.device.type == "cuda"):
            t = t.to(memory_format=torch.channels_last)
        return t

    def _enc(self, x):
        """编码器前向。冻结时走 no_grad，省掉梯度图构建的开销。

        编码器冻结后反向不会经过它，但它输出的激活仍会挂在计算图上
        （因为下游要反传）。
        用 no_grad 包起来，编码器内部的中间张量就完全不进图，省的是激活显存
        和 graph 构建时间。

        只在 freeze_encoder 时生效；正常训练走原路径，行为完全不变。
        """
        if getattr(self, '_enc_frozen', False):
            with torch.no_grad():
                return self.encoder(x)
        return self.encoder(x)

    def _encode_with_skips(self, x):
        """编码器前向，skip_mode 开时顺带拿回浅层特征。

        返回 (enc_feature, skips)；skips=None（关）或 {'1':208级,'2':104级,'3':52级}。
        冻结编码器时和 _enc 一样走 no_grad。
        """
        if getattr(self, 'skip_mode', 'off') == 'off':
            return self._enc(x), None
        if getattr(self, '_enc_frozen', False):
            with torch.no_grad():
                out, sk = self.encoder(x, return_skips=True)
        else:
            out, sk = self.encoder(x, return_skips=True)
        return out, sk

    def _skip_delta(self, fuser, skips, detach=False):
        """SkipFusion 前向：没有模块 / 没 skips 时返回 None。"""
        if fuser is None or skips is None:
            return None
        if detach:
            return fuser({k: v.detach() for k, v in skips.items()})
        return fuser(skips)

    def _detail_delta(self, target, pre, mask=None):
        """分支 A（无高通）：Δ = target - decoder 原始输出（全频差异）。

        颜色改不改不重要，保留完整差异：高频纹理 + 低频颜色/亮度都交给
        DetailHead 学习如何应用到同姿态的 decoder 输出（swap）上；
        mask 内生效。
        """
        try:
            if str(self.options.get('detail_cond', 'delta')).strip().lower() != 'delta':
                return None
            if target is None or pre is None:
                return None
            d = (target - pre).detach()
            if mask is not None:
                m = mask.detach()
                if m.dim() == 3:
                    m = m.unsqueeze(1)
                if m.shape[-2:] != d.shape[-2:]:
                    m = torch.nn.functional.interpolate(
                        m, size=d.shape[-2:], mode='bilinear', align_corners=False)
                if m.shape[1] != d.shape[1]:
                    m = m.expand(-1, d.shape[1], -1, -1)
                d = d * m.clamp(0.0, 1.0)
            return d
        except Exception:
            return None

    def _mask_unet_predict(self, branch, img_pre, old_mask=None, img_in=None):
        """-m 后缀：共享 MaskUNet 从「原图 RGB + 解码器 RGB pred_pre」预测遮罩。
        同一个输入点汇总：原图（src/dst/swap 对应输入）+ decoder 干净几何 RGB，
        沿 channel 拼接成 6ch；不经过 Inter（仅用 decoder 的 pre-detail 输出作辅路）。"""
        if not getattr(self, 'mask_unet_enabled', False):
            return old_mask
        head = getattr(self, 'mask_unet_head', None)
        if head is None or img_pre is None:
            return old_mask
        try:
            x = img_pre
            if img_in is not None:
                if img_in.shape[-2:] != img_pre.shape[-2:]:
                    img_in = torch.nn.functional.interpolate(
                        img_in, size=img_pre.shape[-2:], mode='bilinear', align_corners=False)
                if img_in.dtype != img_pre.dtype:
                    img_in = img_in.to(dtype=img_pre.dtype)
                x = torch.cat([img_in, img_pre], dim=1)
            return head(x)
        except Exception:
            return old_mask

    def _fusion_apply(self, head, pred, input_img, mask, feat=None, input_mask=None, combine_mask=False):
        """实验 H2：FusionHead(pred, input_img, mask, feat, input_mask) ->
        (fused_full, m, flow, inmask_aligned)；mask 原样返回；flow/align 缓存。"""
        if head is None:
            return pred, mask
        try:
            # 遮罩分支只用遮罩监督训练，不让 fusion loss 反向改写 mask 分支
            mask_in = mask.detach() if torch.is_tensor(mask) else mask
            out = head(pred, input_img, mask_in, feat, input_mask, combine_mask)
            if isinstance(out, tuple) and len(out) >= 3:
                try:
                    _cache = getattr(self, '_fusion_flow_cache', None)
                    if _cache is None:
                        _cache = {}
                        self._fusion_flow_cache = _cache
                    _cache[id(head)] = out[2]
                    if len(out) >= 4 and out[3] is not None:
                        _ac = getattr(self, '_fusion_align_cache', None)
                        if _ac is None:
                            _ac = {}
                            self._fusion_align_cache = _ac
                        _ac[id(head)] = out[3]
                except Exception:
                    pass
                return out[0], out[1]
            return out[0], out[1] if isinstance(out, tuple) and len(out) >= 2 else mask
        except Exception:
            return pred, mask

    def _fusion_align(self, head):
        try:
            if head is None:
                return None
            _ac = getattr(self, '_fusion_align_cache', None)
            if not _ac:
                return None
            return _ac.pop(id(head), None)
        except Exception:
            return None

    def _fusion_mask_align_loss(self, aligned, target_mask):
        """实验 H2：warped input mask 对齐 pred mask（边界带加权 L1）。"""
        try:
            if aligned is None or target_mask is None:
                return None
            tm = target_mask
            if tm.dim() == 3:
                tm = tm.unsqueeze(1)
            if tm.shape[1] != 1:
                tm = tm[:, :1]
            tm = tm.clamp(0.0, 1.0)
            am = aligned
            if am.dim() == 3:
                am = am.unsqueeze(1)
            if am.shape[1] != 1:
                am = am[:, :1]
            am = am.clamp(0.0, 1.0)
            w = 1.0 + 3.0 * self._fusion_band(tm)
            diff = (am - tm).abs()
            return (diff * w).flatten(1).mean(dim=1)
        except Exception:
            return None

    def _fusion_flow(self, head):
        try:
            if head is None:
                return None
            _cache = getattr(self, '_fusion_flow_cache', None)
            if not _cache:
                return None
            return _cache.pop(id(head), None)
        except Exception:
            return None

    def _fusion_flow_reg_loss(self, flow):
        try:
            if flow is None:
                return None
            sx = (flow[:, :, :, 1:] - flow[:, :, :, :-1]).abs().mean(dim=[1, 2, 3])
            sy = (flow[:, :, 1:, :] - flow[:, :, :-1, :]).abs().mean(dim=[1, 2, 3])
            mag = (flow * flow).mean(dim=[1, 2, 3])
            return sx + sy + 0.001 * mag
        except Exception:
            return None

    def _fusion_band(self, mask):
        m = mask
        if m.dim() == 3:
            m = m.unsqueeze(1)
        if m.shape[1] != 1:
            m = m[:, :1]
        m = m.clamp(0.0, 1.0)
        dil = torch.nn.functional.max_pool2d(m, kernel_size=9, stride=1, padding=4)
        ero = -torch.nn.functional.max_pool2d(-m, kernel_size=9, stride=1, padding=4)
        return (dil - ero).clamp(0.0, 1.0)

    def _fusion_composite_loss(self, fw, pred_key, target, target_mask):
        """实验 H：fused_full 对干净原图全图 L1（边界带 ×4 权重）。"""
        try:
            pred = fw.get(pred_key)
            if pred is None:
                return None
            tm = target_mask
            if tm.dim() == 3:
                tm = tm.unsqueeze(1)
            if tm.shape[1] != 1:
                tm = tm[:, :1]
            tm = tm.clamp(0.0, 1.0)
            band = self._fusion_band(tm)
            w = 1.0 + 3.0 * band
            diff = (pred - target).abs().mean(dim=1)
            return (diff * w).flatten(1).mean(dim=1)
        except Exception:
            return None

    def _detail(self, head, img, mask=None, feat=None, in_img=None):
        if head is None:
            return img
        # 条件输入（分支 A）：Δ_hp 差异图 in_img + 预测遮罩（detach）+ CoordConv + decoder 特征
        _cm = mask.detach() if mask is not None else None
        try:
            out = head(img, cond_mask=_cm, feat=feat, cond_img=in_img)
        except TypeError:
            out = head(img)
        # masked_training 开：DetailHead 的残差只在模型预测遮罩内生效，遮罩外保持
        # decoder 原样。卷积核是全局共享的，不 gate 的话遮罩内学到的锐化会顺带
        # 作用到遮罩外（预览/合成里能看到背景、头发也被增强）。mask 用 detach，
        # 不走这条路径回传梯度去干扰遮罩分支（遮罩分支自己有 mask loss）。
        if mask is not None and bool(getattr(self, 'masked_training', False)):
            try:
                m = mask.detach()
                if m.dim() == 3:
                    m = m.unsqueeze(1)
                if m.shape[-2:] != img.shape[-2:]:
                    m = torch.nn.functional.interpolate(
                        m, size=img.shape[-2:], mode='bilinear', align_corners=False)
                if m.shape[1] == 1 and img.shape[1] != 1:
                    m = m.expand(-1, img.shape[1], -1, -1)
                out = img + (out - img) * m.clamp(0.0, 1.0)
            except Exception:
                pass
        return out

    def _move_leras_model_to_device(self, model):
        # leras ModelBase不是torch.nn.Module，但内部LayerBase是；逐层to即可
        try:
            layers = model.get_layers()
        except Exception:
            return
        # channels_last（NHWC）在 cuDNN 上对 3x3 卷积明显更快。本机 5070 实测：
        #   64ch/128x128/batch8: NCHW bf16 0.52ms -> NHWC bf16 0.34ms（1.53x）
        # 相对 NCHW fp32 是 3.41x 对 2.21x。只影响卷积的访存布局，数学不变。
        _cl = bool(self.options.get("channels_last", False)) and self.device.type == "cuda"
        for layer in layers:
            try:
                if _cl:
                    layer.to(self.device, memory_format=torch.channels_last)
                else:
                    layer.to(self.device)
            except (TypeError, RuntimeError):
                # 某些自定义层不接受 memory_format，退回普通迁移
                try:
                    layer.to(self.device)
                except Exception:
                    pass
            except Exception:
                pass

    # --- 分辨率自动重建（Inter 权重） ---
    def _auto_resize_inter(self, resolution):
        """dat 的 resolution 与 Inter 权重不一致时，按 resize_inter 自动重建 Inter。

        修复的坑：手工把 liae 的 dat resolution 改大（192→256）却没跑工具时，Inter 权重还是
        旧网格 → load_weights 形状不符 → 随机初始化 + 一行 [WARN]，占 82% 参数的 inter 全丢。
        现在改成：先 plan_resize() 判定，needs_resize 才重建（LIAE 的 _inter_AB/_inter_B 一起）。

        三条硬约束：
          · 正常模型（dat 与权重同分辨率）只做**只读**探测，不写任何文件；
          · 判定不了（DFLite / 架构多解 / 权重缺失 / dat 异常）→ 打一行说明，走原流程，不抛异常；
          · 重建失败（resize_inter 内部已回滚）→ 打 ERROR，退回权重实际分辨率继续加载，
            训练照常启动 —— 绝不让"重建没成"变成"模型起不来"。
        返回本次加载实际要用的 resolution。
        """
        try:
            from models.Model_SAEHD.resize_inter import ResizeError, apply_plan, plan_resize
        except Exception as _e:                       # 模块缺失也不该阻断训练
            io.log_info(f'[RESIZE] 跳过：resize_inter 不可用（{type(_e).__name__}: {_e}）')
            return resolution

        # 只看**当前模型自己**有没有 inter 权重。目录里别的模型（如 R512_SAEHD）的
        # inter*.pth 不能被当成「要 resize 的模型」：以前 _locate_model 是扫整目录的
        # *_inter*.pth 反推名字，当前模型还在 .npy（没 .pth）时就会被按别的模型的
        # 分辨率处理（还会备份改别人的文件），最后连本模型的 resolution 都被带偏 ——
        # inter 建成别人的形状、跟自己的 .npy 对不上 → 转换报 inter 失败。
        _mn = str(self.get_model_name() or '')
        _root = Path(self.get_model_root_path())
        if _mn and not any((_root / (_mn + _s)).is_file()
                           for _s in ('_inter.pth', '_inter_AB.pth', '_inter_B.pth')):
            io.log_info('[RESIZE] 跳过：当前模型还没有 inter 权重'
                        '（.npy 未转换，或首次训练）—— 不扫描目录里别的模型')
            return resolution

        try:
            plan = plan_resize(_root, resolution, model_name=_mn or None)
        except ResizeError as _e:
            io.log_info(f'[RESIZE] 跳过：{_e}')
            return resolution
        except Exception as _e:
            io.log_info(f'[RESIZE] 跳过：判定失败（{type(_e).__name__}: {_e}）')
            return resolution

        # plan_resize() 本身不碰磁盘；need_resize=False 是正常模型的常态，直接什么都不做。
        if not plan.need_resize:
            io.log_info('[RESIZE] 跳过：已是目标分辨率')
            return resolution

        _label = 'liae，inter_AB+inter_B' if plan.archi_type == 'liae' else 'df，inter'
        io.log_info(f'[RESIZE] {plan.old_res} → {plan.new_res}（{_label}）自动重建')

        # apply_plan 就是 resize_model(..., dry_run=False) 的写盘分支（备份→写临时→校验→
        # replace→写 dat→整体校验，失败自动回滚）。这里复用上面已经算好的 plan，
        # 避免 resize_model 内部再 plan 一次，也保证"一次加载只重采样一次"。
        try:
            apply_plan(plan, verbose=True)
        except ResizeError as _e:
            io.log_info(f'[RESIZE] 失败：{_e}（继续用原权重）')
            return self._resize_fallback_resolution(plan)
        except Exception as _e:
            io.log_info(f'[RESIZE] 失败：{type(_e).__name__}: {_e}（继续用原权重）')
            return self._resize_fallback_resolution(plan)

        # dat 已被写成新分辨率（+ _resize_history），重读一遍保证 options 与磁盘一致
        try:
            import pickle
            _dat = Path(self.get_strpath_storage_for_file('data.dat'))
            self.options.update(pickle.loads(_dat.read_bytes()).get('options', {}))
            resolution = int(self.options['resolution'])
        except Exception as _e:
            io.log_info(f'[RESIZE] 警告：dat 重读失败（{type(_e).__name__}: {_e}），'
                        f'沿用 resolution={resolution}')
        io.log_info(f'[RESIZE] 完成：Inter 已重建到 {resolution}（Encoder/Decoder 与分辨率无关，未动）')
        # 优化器状态按参数形状存档：inter 形状变了，src_dst_opt 必然读不回去 → 会被重置。
        # 这不是权重丢失（encoder/inter/decoder 全部完好），只是动量/二阶矩从头开始。
        io.log_info('[RESIZE] 提示：优化器状态与 inter 形状绑定，重建后优化器会被重置'
                    '（src_dst_opt 重置属预期，网络权重未受影响）。')
        return resolution

    def _resize_fallback_resolution(self, plan):
        """重建失败后：退回权重的实际分辨率，让原权重能被完整加载（而不是被随机初始化顶掉）。"""
        io.log_info(f'[RESIZE] [ERROR] 本次按原分辨率 {plan.old_res} 继续训练（Inter 未重建，原权重完好）；'
                    f'dat 里仍记着 {plan.new_res}，排除故障后重启会自动重试。')
        return int(plan.old_res)

    # --- 维度自动转换（Net2WiderNet） ---
    def _auto_resize_dims(self):
        """dat 的 e_dims / ae_dims / d_dims / d_mask_dims 与权重实际形状不一致时，
        自动做维度转换（resize_dims 的 Net2WiderNet：加宽函数保持、缩窄按重要性）。

        与分辨率(_auto_resize_inter)同一条思路：
          · 一致（常态）→ 只读探测，不写任何文件；
          · 不一致 → plan_dims + apply_dims_plan（备份 *.bak.<时间戳>，写完改 dat）；
          · 失败 → 打日志并退回**权重**的维度继续加载（旧权重不能被随机初始化顶掉）。
        """
        try:
            from models.Model_SAEHD import resize_dims as _rd
        except Exception as _e:                                # noqa: BLE001
            io.log_info(f'[DIMS] 跳过：resize_dims 不可用（{type(_e).__name__}: {_e}）')
            return
        _mn = str(self.get_model_name() or '')
        _root = Path(self.get_model_root_path())
        if not _mn or not (_root / (_mn + '_encoder.pth')).is_file():
            return                                             # 首次训练 / 还没权重
        try:
            wd = _rd.infer_dims(_root, _mn)
        except Exception as _e:                                # noqa: BLE001
            io.log_info(f'[DIMS] 跳过：读不出权重维度（{type(_e).__name__}: {_e}）')
            return
        keys = ('e_dims', 'ae_dims', 'd_dims', 'd_mask_dims')
        try:
            want = {k: int(self.options.get(k, wd[k])) for k in keys}
        except Exception:                                      # noqa: BLE001
            return
        if all(want[k] == int(wd[k]) for k in keys):
            return
        io.log_info('[DIMS] dat 维度 %s 与权重 %s 不一致 → 自动转换'
                    % (' '.join('%s=%d' % (k, want[k]) for k in keys),
                       ' '.join('%s=%d' % (k, wd[k]) for k in keys)))
        try:
            plan = _rd.plan_dims(_root, _mn, **want)
            _rd.apply_dims_plan(plan, verbose=True)
        except Exception as _e:                                # noqa: BLE001
            io.log_info(f'[DIMS] [ERROR] 转换失败：{type(_e).__name__}: {_e}；'
                        f'本次按权重原维度继续（dat 仍记着新维度，修好后重启会重试）')
            for k in keys:
                self.options[k] = int(wd[k])
            return
        try:
            import pickle
            _dat = Path(self.get_strpath_storage_for_file('data.dat'))
            self.options.update(pickle.loads(_dat.read_bytes()).get('options', {}))
        except Exception as _e:                                # noqa: BLE001
            io.log_info(f'[DIMS] 警告：dat 重读失败（{type(_e).__name__}: {_e}）')
        io.log_info('[DIMS] 完成：' + ' '.join('%s=%d' % (k, int(self.options.get(k, 0) or 0))
                                               for k in keys))

    # --- initialization ---
    def on_initialize(self):
        eager = self.options.get('eager_mode', False)
        if eager:
            # XLA 模式：跳过 leras CUDA 设备枚举，直接初始化 CPU 设备上下文
            self.model_data_format = 'NCHW'
            nn.initialize(data_format=self.model_data_format)
        else:
            device_config = nn.getCurrentDeviceConfig()
            devices = device_config.devices
            self.model_data_format = 'NCHW'
            nn.initialize(device_config, data_format=self.model_data_format)
        del eager

        self.device = self._select_device()

        self.resolution = resolution = int(self.options['resolution'])

        # ── 分辨率自动重建 ──────────────────────────
        # 唯一入口：plan_resize() 判定 → needs_resize 才 apply_plan()。
        # 首次运行（还没有权重）直接跳过；其余情况由 _auto_resize_inter 负责
        # "跳过 / 重建 / 失败回退"三种结局，且绝不抛异常。
        if not self.is_first_run():
            # 维度转换先做（改 ae_dims 会改 inter 形状），再做分辨率重建（inter 重采样）
            self._auto_resize_dims()
            resolution = int(self.options['resolution'])
            resolution = self._auto_resize_inter(resolution)
            self.resolution = resolution

        self.face_type = {
            'h': FaceType.HALF,
            'mf': FaceType.MID_FULL,
            'f': FaceType.FULL,
            'wf': FaceType.WHOLE_FACE,
            'head': FaceType.HEAD,
        }[self.options['face_type']]

        if 'eyes_prio' in self.options:
            self.options.pop('eyes_prio')

        self.eyes_mouth_prio = bool(self.options['eyes_mouth_prio'])
        self.eyes_scale = float(self.options.get('eyes_scale', 1.0) or 1.0)
        self.mouth_scale = float(self.options.get('mouth_scale', 1.0) or 1.0)
        self.masked_training = bool(self.options['masked_training'])
        self.blur_out_mask = bool(self.options['blur_out_mask'])
        # 精度：一个字符串管四种档位。use_bf16 保留成派生属性，
        # 因为 archi 构建和几处历史代码还在读它。
        self.precision = precision.normalize(self.options.get('precision', None)
                                            or ('bf16' if bool(self.load_or_def_option('use_bf16', True))
                                                else 'fp32'))
        self.use_bf16 = (self.precision == 'bf16')
        self.use_fp16 = (self.precision == 'fp16')
        self.use_fp8 = (self.precision == 'fp8')

        # ★ fp16 + 大模型会溢出，开训前就说清楚。
        #
        #   实测 DF-UDT416（r416/ae320）：encoder 的激活值逐层放大约 10 倍，
        #   down5 的 conv 输出 65500，正好顶到 fp16 上限 65504。
        #
        # ★ 但「所以该用 bf16」这个结论在 4.1-1211-b10 之后**反转了**。
        #
        #   原来安全区用 `autocast(enabled=False)` 回 fp32，而 nn.py 无条件开了
        #   allow_tf32=True，于是那三段实际跑的是 TF32（~20 TFLOPS）而不是 tensor
        #   core（~40 TFLOPS）—— 而它们占 fp16 档 30~49% 的前向 FLOPs。
        #   改前实测 fp16 比 bf16 慢 66%（450 vs 270 ms/iter）。
        #
        #   把安全区换成 bf16（指数位同样 8 位，溢出保护等价）之后（同配置：
        #   DF-udt416 / ae320 / e80 / d80 / d_mask32 / bs2 / GAN 关）：
        #       bf16  4.0 it/s   (250 ms/步)
        #       fp16  4.5 it/s   (222 ms/步)   ->  fp16 反而快 12.5%
        #
        #   所以在 Volta(V100) / Turing(16 系) 这些**没有 bf16、只能跑 fp16** 的卡上，
        #   fp16 现在是最优选择，不是「将就」。Ampere 之后两者都支持，按这个实测
        #   也是 fp16 略快。
        #
        #   详细数据见 app/docs/50-FP16-OVERFLOW.md（那份是改前的，数字已过时）。
        if self.precision == "fp16" and self.is_training:
            try:
                _res = int(self.options.get("resolution", 0) or 0)
                _ae = int(self.options.get("ae_dims", 0) or 0)
                if _res >= 384 or _ae >= 320:
                    io.log_info(
                        "[精度] fp16 · resolution=%d、ae_dims=%d\n"
                        "       encoder 尾段 / decoder 尾部 / mask 分支已自动走 bf16 安全区"
                        "（指数位同 fp32，不会溢出）。\n"
                        "       激活值另有 ±60000 裁剪保护。\n"
                        "       前几步若仍出现 nan，会在 3 步内自动降级到 bf16 继续训练。"
                        % (_res, _ae))
            except Exception:                                  # noqa: BLE001
                pass
        # 精度状态机：scaler / NaN 计数 / 自动降级都在这里面
        self._prec = precision.PrecisionKeeper(
            self.precision, enabled=bool(self.is_training),
            nan_guard=bool(self.options.get('nan_guard', False)), name='SAEHD')

        # 统一走 parse_archi_string：它支持第三段 DFLite 修饰符（df-udt-l / -l5 / -l3 / -lx ...），
        # 两段式旧写法（df-ud）行为不变。
        _parsed = parse_archi_string(self.options['archi'])
        if _parsed is None:
            io.log_info(f"[archi] 无法解析 {self.options['archi']!r}，回退到 df-ud")
            archi_type, archi_opts, archi_mod = 'df', 'ud', ''
        else:
            archi_type, archi_opts, archi_mod = _parsed

        self.archi_type = archi_type
        self.archi_opts = archi_opts
        self.archi_mod = archi_mod
        self.is_lite = archi_is_lite(archi_mod)

        # 兼容旧数据：archi 可能被误存为 'SAEHD' 而非 'df-ud'
        if self.archi_type not in ('df', 'liae'):
            self.archi_type = 'df'
            self.archi_opts = 'ud'
            self.archi_mod = archi_mod

        ae_dims = int(self.options['ae_dims'])
        e_dims = int(self.options['e_dims'])
        d_dims = int(self.options['d_dims'])
        d_mask_dims = int(self.options['d_mask_dims'])

        self.pretrain = bool(self.options['pretrain'])
        if getattr(self, 'pretrain_just_disabled', False):
            self.set_iter(0)

        # 预训练单解码器支路：仅 DF 架构 + 预训练 时生效。
        # 生效时只跑 src 支路前向/反向，decoder_dst 不参与训练，
        # 保存时由 _sync_pretrain_single_decoder() 把权重同步过去。
        self.pretrain_single_decoder = bool(
            self.pretrain
            and self.archi_type == 'df'
            and bool(self.options.get('pretrain_single_decoder', False))
        )
        if self.pretrain_single_decoder:
            io.log_info('[预训练] 已启用「单解码器支路」：只训练 encoder/inter/decoder_src，'
                        'decoder_dst 不参与前向与反向，保存时自动同步权重。')

        optimizer_name = str(self.options.get('optimizer', 'adabelief'))

        use_fp16 = False
        use_bf16 = False
        if self.is_exporting:
            _prec = os.environ.get('DFM_EXPORT_PRECISION', '')
            if _prec == 'bf16':
                use_bf16 = True

        self.gan_power = gan_power = 0.0 if self.pretrain else float(self.options['gan_power'])
        random_warp = False if self.pretrain else bool(self.options['random_warp'])
        random_src_flip = True if self.pretrain else bool(self.random_src_flip)
        random_dst_flip = True if self.pretrain else bool(self.random_dst_flip)
        random_hsv_power = 0.0 if self.pretrain else float(self.options['random_hsv_power'])
        # 随机遮挡 / 随机噪点：与 random_warp 相互独立，开关互不影响，也不随预训练改变
        random_occlusion = bool(self.options.get('random_occlusion', False))
        random_noise = bool(self.options.get('random_noise', False))
        # 随机偏色：算法为 none 时整个功能关闭（目标不加偏色，loss 也不做色彩迁移）
        self.random_color_alg = str(self.options.get('random_color_alg', 'none') or 'none').strip().lower()
        self.random_color_power = float(self.options.get('random_color_power', 0.0) or 0.0)
        if self.random_color_alg == 'none':
            self.random_color_power = 0.0
        random_color_power = self.random_color_power
        # 目标项**一律不加**偏色（= 原图 A）。原因：
        #   1) 偏色是逐像素双射，A 与 C 的空间结构完全相同；
        #   2) loss 里的 CT 已经把色彩中性化，在 A 的色空间比较与在 C 的色空间比较等价。
        # 所以「C 作为目标」是多余的，而保持 A 能让预览里的「原图」列不被偏色污染。
        random_color_cast_target = 0.0

        # 冻结 dst 解码器时，dst 支路**完全不参与训练**（前向都被 _forward_df_src_only 跳过），
        # 所以没必要再给 dst 做数据增强：既省生成器算力，也让预览里的 dst 直接就是原图。
        _freeze_dst_branch = ('df' in archi_type) and bool(self.options.get('freeze_decoder_dst', False))
        # freeze_non_detail（-e 只训练 DetailHead，冻结全部 decoder）时同样关闭 dst 侧随机扭曲：
        # src 保持扭曲让后处理学补细节，dst 保持干净对齐，预览/合成才能直接看出效果
        _mod_flags = str(archi_mod or '').strip().lower()
        _has_edge_mod = ('e' in _mod_flags) and not archi_is_lite(archi_mod)
        _fnd_dst_clean = (bool(self.options.get('freeze_non_detail', False))
                          and _has_edge_mod)
        random_warp_dst = False if (_freeze_dst_branch or _fnd_dst_clean) else random_warp
        if _fnd_dst_clean and random_warp:
            io.log_info('[FREEZE] 只训练后处理：dst 侧随机扭曲已关闭（src 仍随机扭曲），便于观察效果')
        random_occlusion_dst = False if _freeze_dst_branch else random_occlusion
        random_noise_dst = False if _freeze_dst_branch else random_noise
        random_hsv_power_dst = 0.0 if _freeze_dst_branch else random_hsv_power
        # 冻结 dst 时**保留随机偏色**给 dst：它同时充当 dst 的输入与 dst 的目标
        # （把偏色后的 dst 直接当成 dst 的「原图」）。dst 支路此时不参与训练，纯为预览：
        # 这样四种预览里 dst 的列全带偏色，能直观检验颜色矫正能力。
        # 未冻结时仍保持「目标项不加偏色」（目标 = 干净原图）。
        random_color_cast_target_dst = random_color_power if _freeze_dst_branch else 0.0
        self.edge_enhance_power = float(self.options.get('edge_enhance_power', 0.0) or 0.0)
        if _freeze_dst_branch:
            io.log_info('[冻结dst] dst 支路不参与训练：已关闭 dst 侧的随机扭曲/遮挡/噪点/HSV，'
                        '但保留随机偏色（偏色后的 dst 直接当作 dst 的原图，便于观察颜色矫正）。')

        if self.pretrain:
            self.options_show_override['random_warp'] = False
            self.options_show_override['gan_power'] = 0.0
            self.options_show_override['random_hsv_power'] = 0.0
            self.options_show_override['face_style_power'] = 0.0
            self.options_show_override['bg_style_power'] = 0.0
            self.options_show_override['uniform_yaw'] = True

        ct_mode = self.options['ct_mode']
        if ct_mode == 'none':
            ct_mode = None

        # ---- 功能后缀（只由 archi 第三段决定，不是可开关 option）----
        #   c = color : SkipFusion color 跳跃连接（浅层低频颜色场）
        #   e = edge  : 后处理/边缘模块（DetailHead 细节增强 + FlowFusion 扭曲贴合/合成）
        #   m = mask  : 标准 U-Net 跳跃连接遮罩分支（不走 inter/decoder mask）
        # 后缀可组合，如 df-ud-ce、df-ud-cem；同一 archi 对应固定权重布局。
        _mod_s = str(archi_mod or '').strip().lower()
        if archi_is_lite(archi_mod):
            self.skip_mode = 'off'
            self.detail_enhance = False
            self.mask_unet_enabled = False
        else:
            self.skip_mode = 'color' if 'c' in _mod_s else 'off'
            self.detail_enhance = ('e' in _mod_s)
            self.mask_unet_enabled = ('m' in _mod_s)
        _sm, _de, _mu = self.skip_mode, self.detail_enhance, getattr(self, 'mask_unet_enabled', False)
        if _sm != 'off' or _de or _mu:
            io.log_info('[ARCHI] 功能后缀 -%s：color=%s · edge=%s · mask_unet=%s'
                        % (_mod_s, _sm == 'color', _de, _mu))
        else:
            _stale = [k for k in ('skip_mode', 'detail_enhance') if k in self.options]
            if _stale:
                io.log_info('[ARCHI] 忽略旧选项 %s：skip / detail 现在只由功能后缀 c/e/m 决定'
                            % ','.join(_stale))

        # ---- 难样本重采样（per-sample loss 高于中位数 → 后面多训练几次）----
        # hard_sample_boost: 每批最多拿多少比例的位置，重放 loss 仍偏高的样本
        #   （0 = 关闭；默认 0.25 → bs8 时最多 2 个位置）。
        # hard_sample_enter / exit: 高于近期中位数 ×enter 进热名单；
        #   降回中位数附近（≤ ×exit）移出热名单。详见 SampleLoaderV4.feedback_losses。
        try:
            self.hard_sample_boost = max(0.0, min(0.5, float(self.options.get('hard_sample_boost', 0.25))))
        except Exception:
            self.hard_sample_boost = 0.25
        try:
            self.hard_sample_enter = max(1.01, float(self.options.get('hard_sample_enter', 1.15)))
        except Exception:
            self.hard_sample_enter = 1.15
        try:
            self.hard_sample_exit = min(self.hard_sample_enter,
                                        max(1.0, float(self.options.get('hard_sample_exit', 1.05))))
        except Exception:
            self.hard_sample_exit = 1.05
        if self.hard_sample_boost > 0.0:
            io.log_info('[HARD] 难样本重采样：每批最多 %.0f%% 位置重放高 loss 样本'
                        '（>中位数×%.2f 进 / ≤×%.2f 出）'
                        % (self.hard_sample_boost * 100.0, self.hard_sample_enter,
                           self.hard_sample_exit))
        # 细节增强的高频监督权重（detail 头/decoder 的高频纹理 L1；0 = 关）
        try:
            self.detail_hf_power = max(0.0, float(self.options.get('detail_hf_power', 0.0)))
        except Exception:
            self.detail_hf_power = 0.0
        if self.detail_enhance and self.detail_hf_power > 0.0:
            io.log_info('[SKIP] 细节全频监督：detail_hf_power=%.2f（匹配全部信息，不做高通）'
                        % self.detail_hf_power)
        # 增强前（decoder 原始输出）的高频监督：防止 decoder 偷懒把高频全交给 DetailHead
        try:
            self.detail_pre_power = max(0.0, float(self.options.get('detail_pre_power', 0.0)))
        except Exception:
            self.detail_pre_power = 0.0
        if self.detail_enhance and self.detail_pre_power > 0.0:
            io.log_info('[SKIP] 增强前 decoder 监督：detail_pre_power=%.2f' % self.detail_pre_power)
        if self.detail_enhance:
            try:
                _dcond = str(self.options.get('detail_cond', 'delta')).strip().lower()
            except Exception:
                _dcond = 'delta'
            io.log_info('[DETAIL] 条件模式 detail_cond=%s（delta=Δ差异图 / none=仅 decoder 特征+材质 FiLM）'
                        % _dcond)
        try:
            self.fusion_power = max(0.0, float(self.options.get('fusion_power', 0.0)))
        except Exception:
            self.fusion_power = 0.0
        try:
            self.fusion_flow_power = max(0.0, float(self.options.get('fusion_flow_power', 0.0)))
        except Exception:
            self.fusion_flow_power = 0.0
        try:
            self.fusion_mask_power = max(0.0, float(self.options.get('fusion_mask_power', 0.0)))
        except Exception:
            self.fusion_mask_power = 0.0

        # build model
        input_ch = 3
        self.model_filename_list = []

        # Lite 修饰符 -> DFLiteArchi；无修饰符时仍是 DeepFakeArchi，行为与改动前完全一致。
        # DFLite 里 ae_dims 同时决定瓶颈宽度和解码器输入通道，必须与下面 Inter 的
        # ae_out_ch 一致，所以显式传进去。
        _ArchiClass, _archi_kwargs = build_archi_classes(
            archi_mod, {'ae_dims': ae_dims} if archi_is_lite(archi_mod) else None)
        _archi_extra = {} if archi_is_lite(archi_mod) else {'skip_mode': self.skip_mode}
        model_archi = _ArchiClass(resolution, use_fp16=use_fp16, use_bf16=use_bf16,
                                  opts=archi_opts, **_archi_kwargs, **_archi_extra)
        self.archi_class_name = _ArchiClass.__name__

        if 'df' in archi_type:
            self.encoder = model_archi.Encoder(in_ch=input_ch, e_ch=e_dims, name='encoder')
            encoder_out_ch = self.encoder.get_out_ch() * (self.encoder.get_out_res(resolution) ** 2)

            self.inter = model_archi.Inter(in_ch=encoder_out_ch, ae_ch=ae_dims, ae_out_ch=ae_dims, name='inter')
            inter_out_ch = self.inter.get_out_ch()

            self.decoder_src = model_archi.Decoder(in_ch=inter_out_ch, d_ch=d_dims, d_mask_ch=d_mask_dims, name='decoder_src')
            self.decoder_dst = model_archi.Decoder(in_ch=inter_out_ch, d_ch=d_dims, d_mask_ch=d_mask_dims, name='decoder_dst')
            if getattr(self, 'mask_unet_enabled', False):
                # 共享 MaskUNet 接管遮罩：旧 decoder mask 分支保留权重但不再执行
                self.decoder_src._skip_mask_branch = True
                self.decoder_dst._skip_mask_branch = True

            self.model_filename_list += [
                [self.encoder, 'encoder.pth'],
                [self.inter, 'inter.pth'],
                [self.decoder_src, 'decoder_src.pth'],
                [self.decoder_dst, 'decoder_dst.pth'],
            ]
            # 实验模块：单独存 pth（不动 encoder/inter/decoder 的权重布局 → 旧 pth 可直接加载）
            if self.skip_mode != 'off':
                self.skip_src = model_archi.SkipFusion(self.skip_mode, e_dims, d_dims, name='skip_src')
                self.skip_dst = model_archi.SkipFusion(self.skip_mode, e_dims, d_dims, name='skip_dst')
                self.model_filename_list += [[self.skip_src, 'skip_src.pth'],
                                             [self.skip_dst, 'skip_dst.pth']]
            if self.detail_enhance:
                self.detail_src = model_archi.DetailHead(feat_ch=d_dims * 2, name='detail_src')
                self.detail_dst = model_archi.DetailHead(feat_ch=d_dims * 2, name='detail_dst')
                self.model_filename_list += [[self.detail_src, 'detail_src.pth'],
                                             [self.detail_dst, 'detail_dst.pth']]
                # 实验 H：遮罩外 FlowFusion（固定 mask，只学低分辨率 flow）
                self.fusion_src = model_archi.FusionHead(feat_ch=d_dims * 2, name='fusion_src')
                self.fusion_dst = model_archi.FusionHead(feat_ch=d_dims * 2, name='fusion_dst')
                self.model_filename_list += [[self.fusion_src, 'fusion_src.pth'],
                                             [self.fusion_dst, 'fusion_dst.pth']]
            if getattr(self, 'mask_unet_enabled', False):
                # src/dst/swap 共用一个 MaskUNet 头
                self.mask_unet_head = model_archi.MaskUNet(in_ch=6, base_ch=16, name='mask_unet_head')
                self.model_filename_list += [[self.mask_unet_head, 'mask_unet.pth']]

            if self.is_training and float(self.options['true_face_power']) != 0.0:
                self.code_discriminator = nn.CodeDiscriminator(ae_dims, code_res=self.inter.get_out_res(), name='dis')
                self.model_filename_list += [[self.code_discriminator, 'code_discriminator.pth']]

        elif 'liae' in archi_type:
            self.encoder = model_archi.Encoder(in_ch=input_ch, e_ch=e_dims, name='encoder')
            encoder_out_ch = self.encoder.get_out_ch() * (self.encoder.get_out_res(resolution) ** 2)

            self.inter_AB = model_archi.Inter(in_ch=encoder_out_ch, ae_ch=ae_dims, ae_out_ch=ae_dims * 2, name='inter_AB')
            self.inter_B = model_archi.Inter(in_ch=encoder_out_ch, ae_ch=ae_dims, ae_out_ch=ae_dims * 2, name='inter_B')

            inter_out_ch = self.inter_AB.get_out_ch()
            inters_out_ch = inter_out_ch * 2

            self.decoder = model_archi.Decoder(in_ch=inters_out_ch, d_ch=d_dims, d_mask_ch=d_mask_dims, name='decoder')
            if getattr(self, 'mask_unet_enabled', False):
                self.decoder._skip_mask_branch = True

            self.model_filename_list += [
                [self.encoder, 'encoder.pth'],
                [self.inter_AB, 'inter_AB.pth'],
                [self.inter_B, 'inter_B.pth'],
                [self.decoder, 'decoder.pth'],
            ]
            # 实验模块：单独存 pth（不动 encoder/inter/decoder 的权重布局）
            if self.skip_mode != 'off':
                self.skip_fuse = model_archi.SkipFusion(self.skip_mode, e_dims, d_dims, name='skip_fuse')
                self.model_filename_list += [[self.skip_fuse, 'skip_fuse.pth']]
            if self.detail_enhance:
                self.detail_head = model_archi.DetailHead(feat_ch=d_dims * 2, name='detail_head')
                self.model_filename_list += [[self.detail_head, 'detail_head.pth']]
                self.fusion_head = model_archi.FusionHead(feat_ch=d_dims * 2, name='fusion_head')
                self.model_filename_list += [[self.fusion_head, 'fusion_head.pth']]
            if getattr(self, 'mask_unet_enabled', False):
                self.mask_unet_head = model_archi.MaskUNet(in_ch=6, base_ch=16, name='mask_unet_head')
                self.model_filename_list += [[self.mask_unet_head, 'mask_unet.pth']]

        else:
            raise ValueError(f'Unsupported architecture type: {archi_type}')

        # GAN discriminator
        if self.is_training and gan_power != 0.0:
            self.D_src = nn.UNetPatchDiscriminator(
                patch_size=int(self.options['gan_patch_size']),
                in_ch=input_ch,
                base_ch=int(self.options['gan_dims']),
                name='D_src',
            )
            self.model_filename_list += [[self.D_src, 'GAN.pth']]
            # ★ 启动自检：确认 use_wscale 真的生效了。
            #
            # 踩过的坑：改完 PatchDiscriminator.py 的 use_wscale 之后，训练日志里
            # |w| 仍然是 62.x（xavier 的范数），而全新初始化应该是 3114（normal(std=1)）。
            # 光看 .pyc 时间戳判断不了到底加载了哪份代码，所以这里把事实打出来：
            #   |w| ~3000 档  -> wscale 生效（每层 He 缩放，输出方差跨层不衰减）
            #   |w| ~60 档    -> 还是 xavier，use_wscale 没传进去
            try:
                _dw = [p for p in self.D_src.get_weights() if getattr(p, 'dim', lambda: 0)() >= 2]
                _dwn = float(torch.sqrt(sum(p.detach().pow(2).sum() for p in _dw)))
                _nws = 0
                _ntot = 0
                for _m in self.D_src.modules():
                    if hasattr(_m, 'weight') and hasattr(_m, 'kernel_size'):
                        _ntot += 1
                        if getattr(_m, 'use_wscale', False):
                            _nws += 1
                io.log_info('[GAN] D_src 构建：patch=%d dims=%d 张量=%d |w|=%.1f  conv=%d(wscale %d)'
                            % (int(self.options['gan_patch_size']), int(self.options['gan_dims']),
                               len(self.D_src.get_weights()), _dwn, _ntot, _nws))
                if _nws > 0:
                    io.log_info('[GAN] ⚠ 判别器 conv 仍有 use_wscale（%d 个）—— 旧实现没被替换：'
                                '各层有效步长差几十倍，底层几乎不动，GAN 学不动')
            except Exception:                          # noqa: BLE001
                pass

        # Move leras models to device
        for item in [
            getattr(self, 'encoder', None),
            getattr(self, 'inter', None),
            getattr(self, 'decoder_src', None),
            getattr(self, 'decoder_dst', None),
            getattr(self, 'inter_AB', None),
            getattr(self, 'inter_B', None),
            getattr(self, 'decoder', None),
            getattr(self, 'skip_src', None),
            getattr(self, 'skip_dst', None),
            getattr(self, 'skip_fuse', None),
            getattr(self, 'detail_src', None),
            getattr(self, 'detail_dst', None),
            getattr(self, 'detail_head', None),
            getattr(self, 'fusion_src', None),
            getattr(self, 'fusion_dst', None),
            getattr(self, 'fusion_head', None),
            getattr(self, 'mask_unet_head', None),
            getattr(self, 'code_discriminator', None),
            getattr(self, 'D_src', None),
        ]:
            if item is not None:
                self._move_leras_model_to_device(item)

        # VGG 感知损失特征提取器（懒初始化）
        self.vgg_perceptual_power = float(self.options.get('vgg_perceptual_power', 0.0))  # 默认 0.0：无 VGG 值时关闭
        self.vgg_extractor = None
        if self.is_training and self.vgg_perceptual_power > 0.0:
            try:
                self.vgg_extractor = VGGFeatureExtractor().to(self.device)
                io.log_info(f'[VGG] VGG16 感知损失已启用（权重={self.vgg_perceptual_power}）')
            except Exception as _vgg_e:
                self.vgg_extractor = None
                self.vgg_perceptual_power = 0.0
                # 以前一律报"显存不足"：离线环境其实是下载权重失败（vgg16 的 500 MB
                # 走 torchvision 的 hub 缓存），按显存不足去调 batch_size 是白费。
                _es = str(_vgg_e)
                _is_net = any(k in _es for k in (
                    "urlopen", "URLError", "Connection", "timed out", "download",
                    "SSL", "HTTPS", "Name or service", "getaddrinfo"))
                if _is_net:
                    _hub = ""
                    try:
                        import torch.hub as _th
                        _hub = _th.get_dir()
                    except Exception:
                        pass
                    io.log_info('[VGG] 警告: 拿不到 VGG16 预训练权重（离线 / 被墙），感知损失已自动禁用。')
                    io.log_info('[VGG]   手动放权重到: %s\\checkpoints\\vgg16-397923af.pth 后再开 vgg_perceptual_power'.format(_hub))
                    io.log_info('[VGG]   原始错误: %s' % _es[:200])
                else:
                    io.log_info('[VGG] 警告: VGG16 感知损失初始化失败（多半是显存不足），已自动禁用。')
                    io.log_info('[VGG]   不影响训练；要启用请降低 batch_size / 分辨率。原始错误: %s' % _es[:200])

        # Optimizers
        if self.is_training:
            _lr_raw = self.options.get('lr', 5e-5)
            try:
                lr = float(_lr_raw)
            except (ValueError, TypeError):
                lr = 5e-5
                io.log_info(f'[WARN] 学习率值异常 ({_lr_raw!r})，已重置为 {lr}')
            # lr_cos 是唯一的学习率调度开关：lr_cos != 0 就是开启余弦退火·热重启（SGDR）。
            # 术语：余弦退火=单调下降；余弦退火·热重启=周期性弹回峰值。这里是后者。
            lr_cos = int(self.options.get('lr_cos', 0) or 0)
            # lr_dropout 已移除（实测对训练没有可见收益）：恒为 1.0，即不丢弃任何参数的更新。
            # 老 dat 里残留的 'y' / 'cpu' 一律忽略，见 docs/42-ID-LOSS.md 同一批实验的结论。
            lr_dropout = 1.0

            # ---- 单调余弦退火（单次，不重启）----
            # 术语：余弦退火 = 单调下降到 ~0、不重启；余弦退火·热重启(SGDR) = 周期性弹回峰值。
            # lr_total_steps > 0 时启用前者，且优先于 lr_cos 的热重启。
            # 它必须大致等于实际总步数：设准了跑完时 lr 接近 0；设太远则几乎不退火。
            lr_total_steps = int(self.options.get('lr_total_steps', 0) or 0)
            if lr_total_steps > 0:
                io.log_info("[LR] 单调余弦退火已开启：总步数 %d（跑完时 lr 降到接近 0）" % lr_total_steps)

            # ---- 平台期自动降 lr（针对"训练没有预定总步数"的常态）----
            # factor >= 1.0 视为关闭。patience<=0 时自动按 lr_cos 推导（lr_cos 也没设就给 2000）。
            lr_plateau_factor     = float(self.options.get('lr_plateau_factor', 1.0) or 1.0)
            lr_plateau_patience   = int(self.options.get('lr_plateau_patience', 0) or 0)
            lr_plateau_delta      = float(self.options.get('lr_plateau_delta', 1e-4) or 0.0)
            lr_plateau_min_ratio  = float(self.options.get('lr_plateau_min_ratio', 0.1) or 0.0)
            lr_plateau_partitions = int(self.options.get('lr_plateau_partitions', 1) or 1)
            if lr_plateau_factor < 1.0:
                io.log_info(
                    "[LR] 平台期自动降 lr 已开启：连续 %d 步无改善则 lr x%.2f，下限为初始的 %.0f%%"
                    % (lr_plateau_patience or (lr_cos if lr_cos > 0 else 2000),
                       lr_plateau_factor, lr_plateau_min_ratio * 100))

            optimizer_map = {'adam': nn.Adam, 'adabelief': nn.AdaBelief, 'lion': nn.Lion}
            OptimizerClass = optimizer_map.get(optimizer_name, nn.AdaBelief)
            clipnorm = 1.0 if bool(self.options['clipgrad']) else 0.0

            # ---- 优化器状态精度 ----
            # 权重和梯度始终是 fp32（存档的 .pth 也是 fp32，不受影响）；
            # 只有 ms/vs 这类每参数一份的内部状态按需降到 bf16：
            #   每个参数 4B -> 2B（AdaBelief 两份状态，1.12B 参数能省 4.2 GB）。
            # ★ 已停用（2026-11-05）：优化器状态一律 fp32。
            # 这个特性曾经默认跟着 use_bf16 打开，结果：
            #   - v（二阶矩）存 bf16 后精度只有 8 位，sqrt(v) 抖动 -> step 被放大
            #     -> 中间层激活从 8.8 一路涨到 136/1074 -> decoder 的 sigmoid 被顶进饱和区
            #     -> 输出恒为 1.0（预览整块全白）、梯度归零，模型永久报废；
            #   - 换算下来省的那点显存，换的是"跑几百步后模型变白"这种不可逆损失；
            #   - 而且 bf16 状态走分块就地更新的路径实测极慢（GPU 利用率长期 5%）。
            # ★★ 2026-12 二次实测后**强制关闭**（开关已从配置里移除）。
            #
            #   实测（39M 参数 / 110 张量 / fp32 权重 / 25 步均值）：
            #     m+v fp32        19.36 ms
            #     m+v bf16        38.71 ms   ← 慢 2 倍
            #
            #   原因和 8-bit 状态完全一样：m/v 变成 bf16 之后，和 fp32 的
            #   p / g 混 dtype，优化器主循环每一步都要 cast —— 省下的显存
            #   还不够付转换成本。
            #
            #   早先那次「还快 16%」的实测是在另一个模型/另一个规模上做的，
            #   在 SAEHD 这套权重结构下不成立。
            #
            #   代码保留（AdaBelief/Adam/Lion 的 state_bf16 参数和 bf16 分支都在），
            #   想复现实验可以手工改这一行，但配置里不再暴露开关。
            state_bf16 = False

            # LR warmup：0 = 关闭。乘 lr 的动作在优化器 _get_lr_value() 里做，
            # 这里只按 lr_cos 的同一套方式把选项传给优化器。
            lr_warmup_steps = int(self.options.get('lr_warmup_steps', 0) or 0)
            if lr_warmup_steps > 0:
                io.log_info("[LR] 线性 warmup 已开启：前 %d 步 lr 从 1/%d 逐步升到设定值"
                            % (lr_warmup_steps, lr_warmup_steps))

            if 'df' in archi_type:
                _aux_src_w, _aux_dst_w = [], []
                if self.skip_mode != 'off':
                    _aux_src_w += list(self.skip_src.get_weights())
                    _aux_dst_w += list(self.skip_dst.get_weights())
                if self.detail_enhance:
                    _aux_src_w += list(self.detail_src.get_weights())
                    _aux_dst_w += list(self.detail_dst.get_weights())
                    _aux_src_w += list(self.fusion_src.get_weights())
                    _aux_dst_w += list(self.fusion_dst.get_weights())
                if getattr(self, 'mask_unet_enabled', False):
                    _aux_src_w += list(self.mask_unet_head.get_weights())
                self.src_dst_saveable_weights = (
                    list(self.encoder.get_weights())
                    + list(self.inter.get_weights())
                    + list(self.decoder_src.get_weights())
                    + list(self.decoder_dst.get_weights())
                    + _aux_src_w + _aux_dst_w
                )
                if self.pretrain_single_decoder:
                    # decoder_dst 不参与前向/反向，从优化器参数表摘除，
                    # 省下它的优化器状态（Adam/AdaBelief 每参数 2 份 m/v）。
                    # saveable 仍保留四个模块 -> 存档结构（decoder_dst.pth）不变。
                    self.src_dst_trainable_weights = (
                        list(self.encoder.get_weights())
                        + list(self.inter.get_weights())
                        + list(self.decoder_src.get_weights())
                        + _aux_src_w
                    )
                else:
                    self.src_dst_trainable_weights = self.src_dst_saveable_weights
            else:
                _aux_w = []
                if self.skip_mode != 'off':
                    _aux_w += list(self.skip_fuse.get_weights())
                if self.detail_enhance:
                    _aux_w += list(self.detail_head.get_weights())
                    _aux_w += list(self.fusion_head.get_weights())
                if getattr(self, 'mask_unet_enabled', False):
                    _aux_w += list(self.mask_unet_head.get_weights())
                self.src_dst_saveable_weights = (
                    list(self.encoder.get_weights())
                    + list(self.inter_AB.get_weights())
                    + list(self.inter_B.get_weights())
                    + list(self.decoder.get_weights())
                    + _aux_w
                )
                # ★ 以前 random_warp=False 时优化器参数表会**少掉 inter_AB**：
                #   warp 一开一关，src_dst_opt.pth 里的位置整体错一格，而 inter_AB 和
                #   inter_B 形状完全一样，形状校验发现不了 —— 动量被写进另一条支路，
                #   表现就是「开关几次 warp 之后模型越来越糊」。
                #   现在两条支路都留在参数表里：不开 warp 时 inter_AB 没有梯度，
                #   优化器那一步自然跳过它（p.grad is None -> continue），
                #   但状态槽位不再移动，存档布局与 warp 开关无关。
                self.src_dst_trainable_weights = self.src_dst_saveable_weights

            self.src_dst_opt = OptimizerClass(
                self.src_dst_trainable_weights,
                lr=lr,
                lr_dropout=lr_dropout,
                lr_cos=lr_cos,
                lr_warmup_steps=lr_warmup_steps,
                lr_total_steps=lr_total_steps,
                lr_plateau_factor=lr_plateau_factor,
                lr_plateau_patience=lr_plateau_patience,
                lr_plateau_delta=lr_plateau_delta,
                lr_plateau_min_ratio=lr_plateau_min_ratio,
                lr_plateau_partitions=lr_plateau_partitions,
                clipnorm=clipnorm,
                state_bf16=state_bf16,
                name='src_dst_opt',
            )
            # 布局指纹：随权重一起写进 src_dst_opt.pth 里 zip 内的 _names.json
            # （layout 字段），加载时和本次训练的参数表比对；不一致就整份作废
            # （见 OptimizerBase.layout_matches）。不再单独写 .layout.json 旁挂。
            self.src_dst_opt.layout_tag = '|'.join([
                'enc%d' % len(self.encoder.get_weights()),
                ('inter_AB%d' % len(self.inter_AB.get_weights())) if hasattr(self, 'inter_AB') else ('inter%d' % len(self.inter.get_weights())),
                ('inter_B%d' % len(self.inter_B.get_weights())) if hasattr(self, 'inter_B') else 'nodec',
                'decsrc%d' % len(self.decoder_src.get_weights()) if hasattr(self, 'decoder_src') else 'dec%d' % len(self.decoder.get_weights()),
            ])
            self.model_filename_list += [(self.src_dst_opt, 'src_dst_opt.pth')]

            # 判别器优化器 lr 封顶 3e-4（与热改路径一致）：避免主 lr 很高（如 detail-only
            # 的 7e-4）时判别器一启动就学得过快、GAN 项压过重建造成雪崩
            _d_lr = min(float(lr), 3e-4)
            if float(self.options['true_face_power']) != 0.0 and 'df' in archi_type:
                self.D_code_opt = OptimizerClass(
                    list(self.code_discriminator.get_weights()),
                    lr=_d_lr,
                    lr_dropout=lr_dropout,
                    lr_cos=lr_cos,
                    lr_warmup_steps=lr_warmup_steps,
                    lr_total_steps=lr_total_steps,
                    lr_plateau_factor=lr_plateau_factor,
                    lr_plateau_patience=lr_plateau_patience,
                    lr_plateau_delta=lr_plateau_delta,
                    lr_plateau_min_ratio=lr_plateau_min_ratio,
                    lr_plateau_partitions=lr_plateau_partitions,
                    clipnorm=clipnorm,
                    state_bf16=state_bf16,
                    name='D_code_opt',
                )
                self.model_filename_list += [(self.D_code_opt, 'D_code_opt.pth')]

            if gan_power != 0.0:
                self.D_src_dst_opt = OptimizerClass(
                    list(self.D_src.get_weights()),
                    lr=_d_lr,
                    lr_dropout=lr_dropout,
                    lr_cos=lr_cos,
                    lr_warmup_steps=lr_warmup_steps,
                    lr_total_steps=lr_total_steps,
                    lr_plateau_factor=lr_plateau_factor,
                    lr_plateau_patience=lr_plateau_patience,
                    lr_plateau_delta=lr_plateau_delta,
                    lr_plateau_min_ratio=lr_plateau_min_ratio,
                    lr_plateau_partitions=lr_plateau_partitions,
                    clipnorm=clipnorm,
                    state_bf16=state_bf16,
                    name='GAN_opt',
                )
                self.model_filename_list += [(self.D_src_dst_opt, 'GAN_opt.pth')]

        # Load/init weights
        self._module_info_list = []
        # 结构化的"模块加载失败"事件（供界面渲染常驻横幅，见 /api/train/status 的 warnings[]）
        self.load_events = []
        self._load_events_by_module = {}
        # 这个模型以前有没有权重文件？没有 = 全新模型（4.1 新建的），
        # 此时"加载失败改随机初始化"是预期行为，不该报噪声告警。
        _had_weights = bool(list(self.saved_models_path.glob(self.get_model_name() + '_*.pth')))

        # 优化器集合：权重模块失败时据此找出"与它共享参数"的优化器，
        # 让两者的状态一起清空（按 Parameter 身份判断，不维护手工映射表）。
        _optimizers = [getattr(self, _on, None)
                       for _on in ('src_dst_opt', 'D_code_opt', 'D_src_dst_opt')]
        _optimizers = [o for o in _optimizers if o is not None]
        _load_iter = int(getattr(self, 'iter', 0) or 0)
        try:
            _model_prefix = self.get_model_name()
        except Exception:
            _model_prefix = None
        # 导出（合成/DFM）时不往 stdout 抛事件：那些进程没有界面消费它
        _emit_events = not getattr(self, 'is_exporting', False)
        _pretrain_just_disabled = getattr(self, 'pretrain_just_disabled', False)

        def _do_init_of(model, filename):
            """这次该不该读存档（True = 不读，直接初始化）。逻辑与改动前完全一致。"""
            if _pretrain_just_disabled:
                if not getattr(self, 'pretrain_reset_inter', True):
                    return False          # 保留 inter：不清空、继续读存档
                if 'df' in archi_type:
                    return model is getattr(self, 'inter', None)
                if 'liae' in archi_type:
                    return (model is getattr(self, 'inter_AB', None)
                            or model is getattr(self, 'inter_B', None))
                return False
            if self.is_first_run():
                return True
            if (self.is_training and gan_power != 0.0
                    and model is getattr(self, 'D_src', None)
                    and getattr(self, 'gan_model_changed', False)):
                return True
            return False

        # 预训练转正：重置前先备份 inter，并在训练界面打一条蓝色提示。
        if _pretrain_just_disabled:
            if getattr(self, 'pretrain_reset_inter', True):
                _bks = self._backup_pretrain_inter()
                io.log_info('[notice] 预训练结束：inter 已重置为随机初始化'
                            + ('，原权重已备份（%s）' % '、'.join(_bks) if _bks else ''))
            else:
                io.log_info('[notice] 预训练结束：已按设置保留 inter（pretrain_reset_inter=false）')

        # 加载循环（权重模块 + 优化器）：
        #   任何一个模块加载失败 → 该模块权重重置 + 绑定的优化器状态清空 + 一条结构化事件。
        # 三件事在 module_loader.load_or_init_phase 里是一次原子动作，
        # 不会再出现"权重随机化了、Adam 动量还在"的半重置。
        _phase = module_loader.load_or_init_phase(
            self.model_filename_list,
            path_of=self.get_strpath_storage_for_file,
            do_init_of=_do_init_of,
            optimizers=_optimizers,
            iter_=_load_iter,
            model_prefix=_model_prefix,
            emit=_emit_events)

        for _res in io.progress_bar_generator(_phase, 'Initializing models'):
            model = _res['module']
            filename = _res['filename']
            _event = _res['event']
            if _event is not None:
                # 一条模块失败 = 一条事件（权重已重置 + 绑定的优化器已清空）
                self.load_events.append(_event)
                self._load_events_by_module[_event.get('module')] = _event

            if _res['needs_init']:
                model.init_weights()
                if (_event is not None
                        and not self.is_first_run()
                        and _had_weights          # 全新模型（目录里一个 .pth 都没有）不算"加载失败"
                        and not _pretrain_just_disabled
                        and _emit_events):
                    # 加载失败会静默变成随机初始化，导出时就是纯色/噪声模型。
                    # 结构化事件已经打了（界面横幅用它），这里只补一句"接下来怎么办"。
                    print(f"[WARN] {filename}: 权重已重置为随机初始化（该模块输出将是噪声），"
                          f"事件见上方 [DFL-LOAD-EVENT] 行。")
                    if _event.get('reason') in ('corrupt', 'shape'):
                        print(f"       若源为 DFL 的 .npy，请先运行 "
                              f"python tools/migrate/convert_dfl_tf_to_torch.py --strict 核对转换报告后再重试。")
                status = '已重置'
            else:
                status = '已加载'

            # 统计参数量
            weights = model.get_weights()
            param_count = sum(w.numel() for w in weights) if weights else 0
            module_name = filename.replace('.pth', '')
            self._module_info_list.append((module_name, param_count, status))

        # Split decoder entries: add separate mask sub-entries in module info
        _MASK_LAYER_NAMES = ('upscalem0', 'upscalem1', 'upscalem2', 'upscalem3', 'upscalem4', 'out_convm')
        _DEC_MASK_NAMES = ('decoder_src', 'decoder_dst', 'decoder')
        _new_module_list = []
        for nm, pc, st in self._module_info_list:
            _new_module_list.append((nm, pc, st))
            if nm in _DEC_MASK_NAMES:
                _dec = getattr(self, nm, None)
                if _dec is not None:
                    _mask_pc = 0
                    for _mln in _MASK_LAYER_NAMES:
                        _ml = getattr(_dec, _mln, None)
                        if _ml is not None:
                            _mask_pc += sum(w.numel() for w in _ml.get_weights())
                    if _mask_pc > 0:
                        _new_module_list.append((nm + '_mask', _mask_pc, st))
                        _new_module_list[-2] = (nm, pc - _mask_pc, st)
        self._module_info_list = _new_module_list

        # ── 「只重置 inter、两头却冻结」的提醒 ──────────────────────────────
        #
        # 实测场景：用户删掉 inter.pth 让加载器自己重置（或关预训练触发
        # pretrain_reset_inter），同时 freeze_encoder / freeze_decoder_mask 是 True。
        # inter 是 code 的生成器，decoder 的唯一输入就是它：
        #
        #     encoder(冻结) → inter(随机) → decoder_src(含 mask 头，冻结)
        #
        # 两头都学不动，中间是噪声 —— 输出自然是乱的（mask 经过 sigmoid 后
        # 落在 0.5 附近，看起来像「遮罩不解码」）。这不是加载失败，也不是坏了，
        # 是配置层面的自锁。以前没有任何提示，用户只会觉得模型废了。
        try:
            _st = {nm: s for nm, _pc, s in self._module_info_list}
            _inter_reset = any(v == '已重置' for k, v in _st.items()
                               if k in ('inter', 'inter_AB', 'inter_B'))
            if _inter_reset and self.is_training:
                _locks = []
                if self.options.get('freeze_encoder', False):
                    _locks.append('freeze_encoder')
                if self.options.get('freeze_decoder_mask', False):
                    _locks.append('freeze_decoder_mask')
                if self.options.get('freeze_decoder_dst', False):
                    _locks.append('freeze_decoder_dst')
                if _locks:
                    io.log_info('[notice] inter 已被重置为随机初始化，但 %s 仍处于冻结状态。'
                                % '、'.join(_locks))
                    io.log_info('[notice] inter 是 decoder 的唯一输入（code = inter(encoder(x))）——')
                    io.log_info('[notice] 两头冻结 + 中间随机，decoder 和遮罩头学不到内容，输出会一直是噪声。')
                    io.log_info('[notice] 要恢复，请在参数里关掉冻结（至少解冻 encoder 和 freeze_decoder_mask），')
                    io.log_info('[notice] 或者把 inter 的备份放回去继续原来的训练。')
        except Exception:
            pass

        # Persistent GAN freeze: when GAN is active, freeze encoder + inter layers
        # to prevent GAN training from corrupting feature extractors.
        if self.is_training and self.gan_power != 0.0:
            for w in self.encoder.get_weights():
                if hasattr(w, 'requires_grad'):
                    w.requires_grad_(False)
            if 'df' in self.archi_type:
                for w in self.inter.get_weights():
                    if hasattr(w, 'requires_grad'):
                        w.requires_grad_(False)
            else:
                for w in self.inter_AB.get_weights():
                    if hasattr(w, 'requires_grad'):
                        w.requires_grad_(False)
                for w in self.inter_B.get_weights():
                    if hasattr(w, 'requires_grad'):
                        w.requires_grad_(False)
            # Update module info status
            for i, (nm, pc, _) in enumerate(self._module_info_list):
                frozen_names = ('encoder', 'inter', 'inter_AB', 'inter_B')
                if nm in frozen_names:
                    self._module_info_list[i] = (nm, pc, '已冻结')

        # User-controlled layer freeze (independent of GAN)
        if self.is_training:
            freeze_enc = bool(self.options.get('freeze_encoder', False))
            freeze_int = bool(self.options.get('freeze_inter', False))
            freeze_int_ab = bool(self.options.get('freeze_inter_AB', False))
            freeze_int_b = bool(self.options.get('freeze_inter_B', False))
            freeze_dm = bool(self.options.get('freeze_decoder_mask', False))
            self._enc_frozen = bool(freeze_enc)      # 供 _enc() 决定要不要套 no_grad
            if freeze_enc and hasattr(self, 'encoder'):
                for w in self.encoder.get_weights():
                    if hasattr(w, 'requires_grad'):
                        w.requires_grad_(False)
            if freeze_int and 'df' in self.archi_type and hasattr(self, 'inter'):
                for w in self.inter.get_weights():
                    if hasattr(w, 'requires_grad'):
                        w.requires_grad_(False)
            if freeze_int_ab and 'liae' in self.archi_type and hasattr(self, 'inter_AB'):
                for w in self.inter_AB.get_weights():
                    if hasattr(w, 'requires_grad'):
                        w.requires_grad_(False)
            if freeze_int_b and 'liae' in self.archi_type and hasattr(self, 'inter_B'):
                for w in self.inter_B.get_weights():
                    if hasattr(w, 'requires_grad'):
                        w.requires_grad_(False)
            if freeze_dm:
                for nm in ('decoder_src', 'decoder_dst', 'decoder'):
                    _dec = getattr(self, nm, None)
                    if _dec is not None:
                        for _mln in ('upscalem0', 'upscalem1', 'upscalem2', 'upscalem3', 'upscalem4', 'out_convm'):
                            _ml = getattr(_dec, _mln, None)
                            if _ml is not None:
                                for w in _ml.get_weights():
                                    if hasattr(w, 'requires_grad'):
                                        w.requires_grad_(False)
            # 冻结 dst 解码器（仅 DF 架构：两个解码器分离身份；LIAE 单解码器不适用）
            # 联动：开启 freeze_decoder_dst 时同时冻结 encoder + inter（用户习惯一起开，
            # 训练后期只精修 src 解码器，配合 src-only 前向完全跳过 dst 训练）
            freeze_ddst = bool(self.options.get('freeze_decoder_dst', False))
            if freeze_ddst and 'df' in self.archi_type:
                if hasattr(self, 'decoder_dst'):
                    for w in self.decoder_dst.get_weights():
                        if hasattr(w, 'requires_grad'):
                            w.requires_grad_(False)
                for w in self.encoder.get_weights():
                    if hasattr(w, 'requires_grad'):
                        w.requires_grad_(False)
                if hasattr(self, 'inter'):
                    for w in self.inter.get_weights():
                        if hasattr(w, 'requires_grad'):
                            w.requires_grad_(False)
            # ---- 只训练 DetailHead（-c 分支）：冻结其余全部模块 ----
            # 适用于解码器已经足够清晰、只想让后处理模块快速学细节的阶段。
            _fnd_opt = bool(self.options.get('freeze_non_detail', False))
            self.freeze_non_detail = bool(_fnd_opt and self.detail_enhance)
            if _fnd_opt:
                if not self.detail_enhance:
                    io.log_info('[FREEZE] freeze_non_detail 仅对 -e 后缀有效，已忽略')
                else:
                    _keep_mods = [m for m in (getattr(self, 'detail_src', None),
                                              getattr(self, 'detail_dst', None),
                                              getattr(self, 'detail_head', None)) if m is not None]
                    _keep_ids = set(id(w) for m in _keep_mods for w in m.get_weights())
                    _frozen_mods = ('encoder', 'inter', 'inter_AB', 'inter_B',
                                    'decoder_src', 'decoder_dst', 'decoder',
                                    'skip_src', 'skip_dst', 'skip_fuse')
                    _nfr = 0
                    for _nm in _frozen_mods:
                        _m = getattr(self, _nm, None)
                        if _m is None:
                            continue
                        for _w in _m.get_weights():
                            if id(_w) in _keep_ids:
                                continue
                            if hasattr(_w, 'requires_grad'):
                                _w.requires_grad_(False)
                                _nfr += 1
                    if hasattr(self, 'encoder'):
                        self._enc_frozen = True      # encoder 前向走 no_grad，省显存/时间
                    _ntr = 0
                    for _m in _keep_mods:
                        for _w in _m.get_weights():
                            try:
                                _ntr += int(_w.numel())
                            except Exception:
                                pass
                    io.log_info('[FREEZE] 只训练 DetailHead：冻结 %d 个张量，可训练参数 ≈ %d（detail）'
                                % (_nfr, _ntr))
            # Update module info for user-frozen layers
            for i, (nm, pc, st) in enumerate(self._module_info_list):
                if st != '已冻结':  # don't overwrite GAN freeze status
                    user_frozen = (
                        (freeze_enc and nm == 'encoder')
                        or (freeze_int and nm == 'inter')
                        or (freeze_int_ab and nm == 'inter_AB')
                        or (freeze_int_b and nm == 'inter_B')
                        or (freeze_dm and nm.endswith('_mask'))
                        or (freeze_ddst and nm in ('decoder_dst', 'encoder', 'inter'))
                    )
                    if user_frozen:
                        self._module_info_list[i] = (nm, pc, '已冻结')
            if getattr(self, 'freeze_non_detail', False):
                for i, (nm, pc, st) in enumerate(self._module_info_list):
                    if nm.startswith('detail'):
                        self._module_info_list[i] = (nm, pc, '只训练')
                    elif st != '已冻结':
                        self._module_info_list[i] = (nm, pc, '已冻结')
            # ---- 只训练 FusionHead（实验 H）：冻结包括 DetailHead 在内的其余模块 ----
            _ffo_opt = bool(self.options.get('freeze_fusion_only', False))
            self.freeze_fusion_only = bool(_ffo_opt and self.detail_enhance)
            if _ffo_opt:
                if not self.detail_enhance:
                    io.log_info('[FREEZE] freeze_fusion_only 仅对 -e 后缀有效，已忽略')
                else:
                    _keep_mods2 = [m for m in (getattr(self, 'fusion_src', None),
                                               getattr(self, 'fusion_dst', None),
                                               getattr(self, 'fusion_head', None)) if m is not None]
                    _keep_ids2 = set(id(w) for m in _keep_mods2 for w in m.get_weights())
                    _frozen_mods2 = ('encoder', 'inter', 'inter_AB', 'inter_B',
                                     'decoder_src', 'decoder_dst', 'decoder',
                                     'skip_src', 'skip_dst', 'skip_fuse',
                                     'detail_src', 'detail_dst', 'detail_head')
                    _nfr2 = 0
                    for _nm in _frozen_mods2:
                        _m2 = getattr(self, _nm, None)
                        if _m2 is None:
                            continue
                        for _w in _m2.get_weights():
                            if id(_w) in _keep_ids2:
                                continue
                            if hasattr(_w, 'requires_grad'):
                                _w.requires_grad_(False)
                                _nfr2 += 1
                    if hasattr(self, 'encoder'):
                        self._enc_frozen = True
                    _ntr2 = 0
                    for _m2 in _keep_mods2:
                        for _w in _m2.get_weights():
                            try:
                                _ntr2 += int(_w.numel())
                            except Exception:
                                pass
                    io.log_info('[FREEZE] 只训练 FusionHead：冻结 %d 个张量，可训练参数 ≈ %d（fusion）'
                                % (_nfr2, _ntr2))
            if getattr(self, 'freeze_fusion_only', False):
                for i, (nm, pc, st) in enumerate(self._module_info_list):
                    if nm.startswith('fusion'):
                        self._module_info_list[i] = (nm, pc, '只训练')
                    elif st != '已冻结':
                        self._module_info_list[i] = (nm, pc, '已冻结')
            # ---- 只训练 MaskUNet（-m 后缀）：冻结其余全部模块 ----
            _fmo_opt = bool(self.options.get('freeze_mask_only', False))
            self.freeze_mask_only = bool(_fmo_opt and getattr(self, 'mask_unet_enabled', False))
            if _fmo_opt:
                if not getattr(self, 'mask_unet_enabled', False):
                    io.log_info('[FREEZE] freeze_mask_only 仅对 -m 后缀有效，已忽略')
                else:
                    _keep_mods3 = [m for m in (getattr(self, 'mask_unet_head', None),) if m is not None]
                    _keep_ids3 = set(id(w) for m in _keep_mods3 for w in m.get_weights())
                    _frozen_mods3 = ('encoder', 'inter', 'inter_AB', 'inter_B',
                                     'decoder_src', 'decoder_dst', 'decoder',
                                     'skip_src', 'skip_dst', 'skip_fuse',
                                     'detail_src', 'detail_dst', 'detail_head',
                                     'fusion_src', 'fusion_dst', 'fusion_head')
                    _nfr3 = 0
                    for _nm in _frozen_mods3:
                        _m3 = getattr(self, _nm, None)
                        if _m3 is None:
                            continue
                        for _w in _m3.get_weights():
                            if id(_w) in _keep_ids3:
                                continue
                            if hasattr(_w, 'requires_grad'):
                                _w.requires_grad_(False)
                                _nfr3 += 1
                    if hasattr(self, 'encoder'):
                        self._enc_frozen = True
                    _ntr3 = 0
                    for _m3 in _keep_mods3:
                        for _w in _m3.get_weights():
                            try:
                                _ntr3 += int(_w.numel())
                            except Exception:
                                pass
                    io.log_info('[FREEZE] 只训练 MaskUNet：冻结 %d 个张量，可训练参数 ≈ %d（mask）'
                                % (_nfr3, _ntr3))
            if getattr(self, 'freeze_mask_only', False):
                for i, (nm, pc, st) in enumerate(self._module_info_list):
                    if nm.startswith('mask_unet'):
                        self._module_info_list[i] = (nm, pc, '只训练')
                    elif st != '已冻结':
                        self._module_info_list[i] = (nm, pc, '已冻结')

        # Generators
        if self.is_training:
            training_data_src_path = self.training_data_src_path if not self.pretrain else self.get_pretraining_data_path()
            training_data_dst_path = self.training_data_dst_path if not self.pretrain else self.get_pretraining_data_path()

            use_fast = self.options.get('use_fast_generator', False)

            # ---- 预览用额外输出：偏色但**不含其它增强**的原图 C ----
            # 只在「随机偏色」真正开启时才追加，避免平时白跑一路输出。
            # 它与输入项用同一个 sample_rnd_seed -> 拿到同一份偏色，
            # 所以正好等于「输入项去掉噪点/遮挡/扭曲之后」的那张图。
            _cast_pv_on = (self.random_color_alg != 'none') and (float(self.random_color_power) > 0.0)
            _cast_entry_src = ([{
                'sample_type': SampleProcessor.SampleType.FACE_IMAGE,
                'warp': False,
                'transform': True,
                'channel_type': SampleProcessor.ChannelType.BGR,
                'ct_mode': ct_mode,
                'face_type': self.face_type,
                'random_color_cast': random_color_power,
                'random_hsv_shift_amount': random_hsv_power,
                'data_format': nn.data_format,
                'resolution': resolution,
            }] if _cast_pv_on else [])
            # 冻结 dst 解码器时不加 dst 的偏色原图（预览里也不需要 dst 的偏色列）
            _cast_entry_dst = ([{
                'sample_type': SampleProcessor.SampleType.FACE_IMAGE,
                'warp': False,
                'transform': True,
                'channel_type': SampleProcessor.ChannelType.BGR,
                'face_type': self.face_type,
                'random_color_cast': random_color_power,
                'random_hsv_shift_amount': random_hsv_power_dst,
                'data_format': nn.data_format,
                'resolution': resolution,
            }] if (_cast_pv_on and not _freeze_dst_branch) else [])

            # ---- 预览用「干净原图」项（不带 HSV）----
            # HSV 随机色调同时作用在输入项 & 重建目标项（重建目标 = 变色后的原图），
            # 但预览里的「原图」列仍要显示没变色的原图 → 额外抽一路不带 HSV 的干净原图，
            # 只给 onGetPreview 的 S/D 列显示用；训练只读 samples[0..3]，多余项不进 loss。
            # 无条件带上（hsv 关时它和目标一模一样）→ 训练中途热开 HSV 也有干净原图列可看。
            # preview_only 标记：Trainer 热更新 random_hsv_power 时跳过它（不能被染色）。
            _clean_entry_src = [{
                'sample_type': SampleProcessor.SampleType.FACE_IMAGE,
                'warp': False,
                'transform': True,
                'channel_type': SampleProcessor.ChannelType.BGR,
                'ct_mode': ct_mode,
                'face_type': self.face_type,
                'data_format': nn.data_format,
                'resolution': resolution,
                'preview_only': True,
            }]
            _clean_entry_dst = [{
                'sample_type': SampleProcessor.SampleType.FACE_IMAGE,
                'warp': False,
                'transform': True,
                'channel_type': SampleProcessor.ChannelType.BGR,
                'face_type': self.face_type,
                'data_format': nn.data_format,
                'resolution': resolution,
                'preview_only': True,
            }]
            self._src_cast_idx = 4 if _cast_pv_on else None
            self._dst_cast_idx = 4 if (_cast_pv_on and not _freeze_dst_branch) else None
            self._src_clean_idx = 4 + (1 if self._src_cast_idx is not None else 0)
            self._dst_clean_idx = 4 + (1 if self._dst_cast_idx is not None else 0)
            # 实验 H2：与输入图共享同一份 warp_params 的「已扭曲输入遮罩」
            _inmask_entry_src = [{
                'sample_type': SampleProcessor.SampleType.FACE_MASK,
                'warp': random_warp,
                'transform': True,
                'channel_type': SampleProcessor.ChannelType.G,
                'face_mask_type': SampleProcessor.FaceMaskType.FULL_FACE,
                'face_type': self.face_type,
                'data_format': nn.data_format,
                'resolution': resolution,
            }]
            _inmask_entry_dst = [{
                'sample_type': SampleProcessor.SampleType.FACE_MASK,
                'warp': random_warp_dst,
                'transform': True,
                'channel_type': SampleProcessor.ChannelType.G,
                'face_mask_type': SampleProcessor.FaceMaskType.FULL_FACE,
                'face_type': self.face_type,
                'data_format': nn.data_format,
                'resolution': resolution,
            }]
            self._src_inmask_idx = self._src_clean_idx + 1
            self._dst_inmask_idx = self._dst_clean_idx + 1

            if use_fast:
                # === 快速生成器路径（V4 loader + V2 generator）===
                src_loader = SampleLoaderV4(
                    aligned_path=training_data_src_path,
                    batch_size=self.get_batch_size(),
                    resolution=resolution,
                    use_yaw_sampling=bool(self.options['uniform_yaw']) or self.pretrain,
                )
                dst_loader = SampleLoaderV4(
                    aligned_path=training_data_dst_path,
                    batch_size=self.get_batch_size(),
                    resolution=resolution,
                    use_yaw_sampling=bool(self.options['uniform_yaw']) or self.pretrain,
                )
                # 难样本重采样：把每批最多 boost 比例的位置留给 loss 偏高的样本
                try:
                    src_loader.configure_hard_sampling(
                        getattr(self, 'hard_sample_boost', 0.0),
                        getattr(self, 'hard_sample_enter', 1.15),
                        getattr(self, 'hard_sample_exit', 1.05))
                    dst_loader.configure_hard_sampling(
                        getattr(self, 'hard_sample_boost', 0.0),
                        getattr(self, 'hard_sample_enter', 1.15),
                        getattr(self, 'hard_sample_exit', 1.05))
                except Exception:
                    pass

                src_ct_loader = dst_loader  # always create CT loader for runtime ct_mode switching

                gen_src_outputs = [
                    {
                        'sample_type': SampleProcessor.SampleType.FACE_IMAGE,
                        'warp': random_warp,
                        'random_occlusion': random_occlusion,
                        'random_noise': random_noise,
                        'random_color_cast': random_color_power,
                        'transform': True,
                        'channel_type': SampleProcessor.ChannelType.BGR,
                        'ct_mode': ct_mode,
                        'random_hsv_shift_amount': random_hsv_power,
                        'face_type': self.face_type,
                        'data_format': nn.data_format,
                        'resolution': resolution,
                    },
                    {
                        'sample_type': SampleProcessor.SampleType.FACE_IMAGE,
                        'warp': False,
                        'transform': True,
                        'channel_type': SampleProcessor.ChannelType.BGR,
                        'ct_mode': ct_mode,
                        'face_type': self.face_type,
                        'random_color_cast': random_color_cast_target,
                        # HSV 随机色调同时作用于输入与重建目标（同一 seed → 同一个色调），
                        # 这样目标 = 「变色后的原图」，AE 才会学到丰富色彩（热更新同样两项一起改）
                        'random_hsv_shift_amount': random_hsv_power,
                        'data_format': nn.data_format,
                        'resolution': resolution,
                    },
                    {
                        'sample_type': SampleProcessor.SampleType.FACE_MASK,
                        'warp': False,
                        'transform': True,
                        'channel_type': SampleProcessor.ChannelType.G,
                        'face_mask_type': SampleProcessor.FaceMaskType.FULL_FACE,
                        'face_type': self.face_type,
                        'data_format': nn.data_format,
                        'resolution': resolution,
                    },
                    {
                        'sample_type': SampleProcessor.SampleType.FACE_MASK,
                        'warp': False,
                        'transform': True,
                        'channel_type': SampleProcessor.ChannelType.G,
                        'face_mask_type': SampleProcessor.FaceMaskType.EYES_MOUTH,
                        'face_type': self.face_type,
                        'data_format': nn.data_format,
                        'resolution': resolution,
                    },
                ] + _cast_entry_src + _clean_entry_src + _inmask_entry_src

                gen_dst_outputs = [
                    {
                        'sample_type': SampleProcessor.SampleType.FACE_IMAGE,
                        'warp': random_warp_dst,
                        'random_occlusion': random_occlusion_dst,
                        'random_noise': random_noise_dst,
                        'random_color_cast': random_color_power,
                        'transform': True,
                        'channel_type': SampleProcessor.ChannelType.BGR,
                        'face_type': self.face_type,
                        'random_hsv_shift_amount': random_hsv_power_dst,
                        'data_format': nn.data_format,
                        'resolution': resolution,
                    },
                    {
                        'sample_type': SampleProcessor.SampleType.FACE_IMAGE,
                        'warp': False,
                        'transform': True,
                        'channel_type': SampleProcessor.ChannelType.BGR,
                        'face_type': self.face_type,
                        'random_color_cast': random_color_cast_target_dst,
                        'random_hsv_shift_amount': random_hsv_power_dst,
                        'data_format': nn.data_format,
                        'resolution': resolution,
                    },
                    {
                        'sample_type': SampleProcessor.SampleType.FACE_MASK,
                        'warp': False,
                        'transform': True,
                        'channel_type': SampleProcessor.ChannelType.G,
                        'face_mask_type': SampleProcessor.FaceMaskType.FULL_FACE,
                        'face_type': self.face_type,
                        'data_format': nn.data_format,
                        'resolution': resolution,
                    },
                    {
                        'sample_type': SampleProcessor.SampleType.FACE_MASK,
                        'warp': False,
                        'transform': True,
                        'channel_type': SampleProcessor.ChannelType.G,
                        'face_mask_type': SampleProcessor.FaceMaskType.EYES_MOUTH,
                        'face_type': self.face_type,
                        'data_format': nn.data_format,
                        'resolution': resolution,
                    },
                ] + _cast_entry_dst + _clean_entry_dst + _inmask_entry_dst

                self.set_training_data_generators(
                    [
                        SampleGeneratorV2(
                            loader=src_loader,
                            sample_process_options=SampleProcessor.Options(scale_range=[-0.15, 0.15], random_flip=random_src_flip),
                            output_sample_types=gen_src_outputs,
                            resolution=resolution,
                            debug=self.is_debug(),
                            ct_loader=src_ct_loader,
                        ),
                        SampleGeneratorV2(
                            loader=dst_loader,
                            sample_process_options=SampleProcessor.Options(scale_range=[-0.15, 0.15], random_flip=random_dst_flip),
                            output_sample_types=gen_dst_outputs,
                            resolution=resolution,
                            debug=self.is_debug(),
                        ),
                    ]
                )
            else:
                # === 原始生成器路径（SampleGeneratorFace）===
                random_ct_samples_path = training_data_dst_path if ct_mode is not None and not self.pretrain else None

                cpu_count = multiprocessing.cpu_count()
                src_generators_count = cpu_count // 2
                dst_generators_count = cpu_count // 2
                if ct_mode is not None:
                    src_generators_count = int(src_generators_count * 1.5)

                self.set_training_data_generators(
                    [
                        SampleGeneratorFace(
                            training_data_src_path,
                            random_ct_samples_path=random_ct_samples_path,
                            debug=self.is_debug(),
                            batch_size=self.get_batch_size(),
                            sample_process_options=SampleProcessor.Options(scale_range=[-0.15, 0.15], random_flip=random_src_flip),
                            output_sample_types=[
                                {
                                    'sample_type': SampleProcessor.SampleType.FACE_IMAGE,
                                    'warp': random_warp,
                                    'random_occlusion': random_occlusion,
                                    'random_noise': random_noise,
                                    'random_color_cast': random_color_power,
                                    'transform': True,
                                    'channel_type': SampleProcessor.ChannelType.BGR,
                                    'ct_mode': ct_mode,
                                    'random_hsv_shift_amount': random_hsv_power,
                                    'face_type': self.face_type,
                                    'data_format': nn.data_format,
                                    'resolution': resolution,
                                },
                                {
                                    'sample_type': SampleProcessor.SampleType.FACE_IMAGE,
                                    'warp': False,
                                    'transform': True,
                                    'channel_type': SampleProcessor.ChannelType.BGR,
                                    'ct_mode': ct_mode,
                                    'random_color_cast': random_color_cast_target,
                                    'random_hsv_shift_amount': random_hsv_power,
                                    'face_type': self.face_type,
                                    'data_format': nn.data_format,
                                    'resolution': resolution,
                                },
                                {
                                    'sample_type': SampleProcessor.SampleType.FACE_MASK,
                                    'warp': False,
                                    'transform': True,
                                    'channel_type': SampleProcessor.ChannelType.G,
                                    'face_mask_type': SampleProcessor.FaceMaskType.FULL_FACE,
                                    'face_type': self.face_type,
                                    'data_format': nn.data_format,
                                    'resolution': resolution,
                                },
                                {
                                    'sample_type': SampleProcessor.SampleType.FACE_MASK,
                                    'warp': False,
                                    'transform': True,
                                    'channel_type': SampleProcessor.ChannelType.G,
                                    'face_mask_type': SampleProcessor.FaceMaskType.EYES_MOUTH,
                                    'face_type': self.face_type,
                                    'data_format': nn.data_format,
                                    'resolution': resolution,
                                },
                            ] + _cast_entry_src + _clean_entry_src + _inmask_entry_src,
                            uniform_yaw_distribution=bool(self.options['uniform_yaw']) or self.pretrain,
                            generators_count=src_generators_count,
                        ),
                        SampleGeneratorFace(
                            training_data_dst_path,
                            debug=self.is_debug(),
                            batch_size=self.get_batch_size(),
                            sample_process_options=SampleProcessor.Options(scale_range=[-0.15, 0.15], random_flip=random_dst_flip),
                            output_sample_types=[
                                {
                                    'sample_type': SampleProcessor.SampleType.FACE_IMAGE,
                                    'warp': random_warp_dst,
                                    'random_occlusion': random_occlusion_dst,
                                    'random_noise': random_noise_dst,
                                    'random_color_cast': random_color_power,
                                    'transform': True,
                                    'channel_type': SampleProcessor.ChannelType.BGR,
                                    'face_type': self.face_type,
                                    'random_hsv_shift_amount': random_hsv_power_dst,
                                    'data_format': nn.data_format,
                                    'resolution': resolution,
                                },
                                {
                                    'sample_type': SampleProcessor.SampleType.FACE_IMAGE,
                                    'warp': False,
                                    'transform': True,
                                    'channel_type': SampleProcessor.ChannelType.BGR,
                                    'face_type': self.face_type,
                                    'random_color_cast': random_color_cast_target_dst,
                                    'random_hsv_shift_amount': random_hsv_power_dst,
                                    'data_format': nn.data_format,
                                    'resolution': resolution,
                                },
                                {
                                    'sample_type': SampleProcessor.SampleType.FACE_MASK,
                                    'warp': False,
                                    'transform': True,
                                    'channel_type': SampleProcessor.ChannelType.G,
                                    'face_mask_type': SampleProcessor.FaceMaskType.FULL_FACE,
                                    'face_type': self.face_type,
                                    'data_format': nn.data_format,
                                    'resolution': resolution,
                                },
                                {
                                    'sample_type': SampleProcessor.SampleType.FACE_MASK,
                                    'warp': False,
                                    'transform': True,
                                    'channel_type': SampleProcessor.ChannelType.G,
                                    'face_mask_type': SampleProcessor.FaceMaskType.EYES_MOUTH,
                                    'face_type': self.face_type,
                                    'data_format': nn.data_format,
                                    'resolution': resolution,
                                },
                            ] + _cast_entry_dst + _clean_entry_dst + _inmask_entry_dst,
                            uniform_yaw_distribution=bool(self.options['uniform_yaw']) or self.pretrain,
                            generators_count=dst_generators_count,
                        ),
                    ]
                )

            if getattr(self, 'pretrain_just_disabled', False):
                self.update_sample_for_preview(force_new=True)

        # Build merge fn
        self._build_merge_fns()

    def _backup_pretrain_inter(self):
        """把 inter（DF）或 inter_AB/inter_B（LIAE）的存档复制一份，返回备份文件名列表。

        预训练转正会重新初始化这几个模块；上游的做法是直接覆盖，出了问题没处找。
        这里在重置前留 *.pretrain-backup，想回退直接改名即可。
        """
        import shutil
        targets = [x for x in (getattr(self, 'inter', None),
                               getattr(self, 'inter_AB', None),
                               getattr(self, 'inter_B', None)) if x is not None]
        out = []
        for model, filename in self.model_filename_list:
            if not any(model is t for t in targets):
                continue
            src = Path(self.get_strpath_storage_for_file(filename))
            if not src.is_file():
                continue
            dst = src.with_name(src.name + '.pretrain-backup')
            try:
                shutil.copy2(src, dst)
                out.append(dst.name)
            except Exception as e:
                io.log_info('[notice] 备份 %s 失败：%s' % (src.name, e))
        return out

    def get_model_filename_list(self):
        return self.model_filename_list

    def onSave(self):
        # 预训练单支路：保存前先把训练好的 decoder_src 权重同步给 decoder_dst，
        # 保证转正训练时两个解码器都带着预训练好的初始化。
        self._sync_pretrain_single_decoder()
        for model, filename in io.progress_bar_generator(self.get_model_filename_list(), 'Saving', leave=False):
            model.save_weights(self.get_strpath_storage_for_file(filename))

    def _sync_pretrain_single_decoder(self):
        """预训练单支路：把 decoder_src 的权重复制到 decoder_dst。

        预训练阶段两条支路读取同一份多身份数据集，两个解码器结构完全一致，
        因此这次复制是无损的。
        """
        if not getattr(self, 'pretrain_single_decoder', False):
            return
        if not (hasattr(self, 'decoder_src') and hasattr(self, 'decoder_dst')):
            return
        try:
            src_ws = self.decoder_src.get_weights()
            dst_ws = self.decoder_dst.get_weights()
        except Exception as e:
            io.log_info(f'[预训练] 取解码器权重失败，跳过同步：{e}')
            return
        if len(src_ws) != len(dst_ws):
            io.log_info('[预训练] 两个解码器权重数量不一致，跳过同步。')
            return
        with torch.no_grad():
            for dst_w, src_w in zip(dst_ws, src_ws):
                src_data = src_w.data if hasattr(src_w, 'data') else src_w
                dst_w.data.copy_(src_data.to(device=dst_w.device, dtype=dst_w.dtype))
        io.log_info('[预训练] 已把 decoder_src 权重同步到 decoder_dst。')

    def should_save_preview_history(self):
        return (not io.is_colab() and self.iter % (10 * (max(1, self.resolution // 64))) == 0) or (io.is_colab() and self.iter % 100 == 0)

    def export_dfm(self):
        """Export model to .dfm (ONNX) compatible with DeepFaceLab merger pipeline."""
        output_path = self.get_strpath_storage_for_file('model.dfm')

        io.log_info(f'Dumping .dfm to {output_path}')

        # In this repo, many leras layers keep weights as raw torch tensors (not registered Parameters).
        # During ONNX tracing, tensors that require grad cannot be embedded as constants.
        # Export does not need gradients, so we disable them for the exported sub-graph.
        def _disable_grad_for_module_weights(m):
            try:
                ws = m.get_weights()
            except Exception:
                return
            for w in ws:
                try:
                    if hasattr(w, 'requires_grad'):
                        w.requires_grad_(False)
                except Exception:
                    pass

        if self.archi_type.startswith('df'):
            _disable_grad_for_module_weights(self.encoder)
            _disable_grad_for_module_weights(self.inter)
            _disable_grad_for_module_weights(self.decoder_src)
            _disable_grad_for_module_weights(self.decoder_dst)
        else:
            _disable_grad_for_module_weights(self.encoder)
            _disable_grad_for_module_weights(self.inter_AB)
            _disable_grad_for_module_weights(self.inter_B)
            _disable_grad_for_module_weights(self.decoder)

        class _DFMWrapper(torch.nn.Module):
            def __init__(self, parent):
                super().__init__()
                # Register submodules for export
                if parent.archi_type.startswith('df'):
                    self.encoder = parent.encoder
                    self.inter = parent.inter
                    self.decoder_src = parent.decoder_src
                    self.decoder_dst = parent.decoder_dst
                    self.is_df = True
                    self.skip_mode = getattr(parent, 'skip_mode', 'off')
                    self.skip_src = getattr(parent, 'skip_src', None)
                    self.skip_dst = getattr(parent, 'skip_dst', None)
                    self.detail_src = getattr(parent, 'detail_src', None)
                else:
                    self.encoder = parent.encoder
                    self.inter_AB = parent.inter_AB
                    self.inter_B = parent.inter_B
                    self.decoder = parent.decoder
                    self.is_df = False
                    self.skip_mode = getattr(parent, 'skip_mode', 'off')
                    self.skip_fuse = getattr(parent, 'skip_fuse', None)
                    self.detail_head = getattr(parent, 'detail_head', None)

            def forward(self, in_face):
                # in_face: NHWC float32 [0..1]
                x = in_face.permute(0, 3, 1, 2).contiguous()
                if hasattr(self, 'model_dtype') and x.dtype != self.model_dtype:
                    x = x.to(self.model_dtype)
                if self.is_df:
                    if self.skip_mode != 'off':
                        _e, _sk = self.encoder(x, return_skips=True)
                        code = self.inter(_e)
                        out_celeb_face, out_celeb_face_mask = self.decoder_src(
                            code, self.skip_src(_sk))
                        _, out_face_mask = self.decoder_dst(code, self.skip_dst(_sk))
                        if self.detail_src is not None:
                            out_celeb_face = self.detail_src(out_celeb_face)
                    else:
                        code = self.inter(self.encoder(x))
                        out_celeb_face, out_celeb_face_mask = self.decoder_src(code)
                        _, out_face_mask = self.decoder_dst(code)
                else:
                    if self.skip_mode != 'off':
                        _e, _sk = self.encoder(x, return_skips=True)
                        inter_b = self.inter_B(_e)
                        inter_ab = self.inter_AB(_e)
                        code_dst = torch.cat([inter_b, inter_ab], dim=1)
                        code_src_dst = torch.cat([inter_ab, inter_ab], dim=1)
                        _sf = self.skip_fuse(_sk)
                        out_celeb_face, out_celeb_face_mask = self.decoder(code_src_dst, _sf)
                        _, out_face_mask = self.decoder(code_dst, _sf)
                        if self.detail_head is not None:
                            out_celeb_face = self.detail_head(out_celeb_face)
                    else:
                        code = self.encoder(x)
                        inter_b = self.inter_B(code)
                        inter_ab = self.inter_AB(code)
                        code_dst = torch.cat([inter_b, inter_ab], dim=1)
                        code_src_dst = torch.cat([inter_ab, inter_ab], dim=1)
                        out_celeb_face, out_celeb_face_mask = self.decoder(code_src_dst)
                        _, out_face_mask = self.decoder(code_dst)

                # Cast outputs to FP32 for ONNX Runtime compatibility
                out_celeb_face = out_celeb_face.to(torch.float32)
                out_celeb_face_mask = out_celeb_face_mask.to(torch.float32)
                out_face_mask = out_face_mask.to(torch.float32)

                # Return NHWC tensors
                out_face_mask = out_face_mask.permute(0, 2, 3, 1).contiguous()
                out_celeb_face = out_celeb_face.permute(0, 2, 3, 1).contiguous()
                out_celeb_face_mask = out_celeb_face_mask.permute(0, 2, 3, 1).contiguous()
                return out_face_mask, out_celeb_face, out_celeb_face_mask

        wrapper = _DFMWrapper(self)
        wrapper.eval()

        # 检测导出精度
        _export_prec = os.environ.get("DFM_EXPORT_PRECISION", "fp32")
        use_fp16_export = _export_prec == "fp16"
        if _export_prec == "fp16":
            # BF16 不被 ONNX Conv 支持，改用 FP16（同为 16 位，ONNX 原生支持）
            wrapper.model_dtype = torch.float16
            for sub in ["encoder", "inter", "decoder_src", "decoder_dst"]:
                m = getattr(wrapper, sub, None)
                if m is not None:
                    try:
                        m.to("cpu", dtype=torch.float16)
                    except Exception:
                        pass
            io.log_info("FP16 导出模式（权重转 FP16）")
        else:
            # FP32 导出：强制所有权重转为 FP32
            for sub in ["encoder", "inter", "decoder_src", "decoder_dst"]:
                m = getattr(wrapper, sub, None)
                if m is not None:
                    try:
                        m.to("cpu", dtype=torch.float32)
                    except Exception:
                        pass

        # FP16/BF16 on CPU is extremely slow; use GPU/XLA if available
        if self.options.get('eager_mode', False) and _XLA_AVAILABLE:
            export_device = xm.xla_device()
        elif _export_prec != "fp32" and torch.cuda.is_available():
            export_device = torch.device("cuda:0")
        else:
            export_device = torch.device("cpu")
        wrapper = wrapper.to(export_device)
        dummy = torch.zeros(1, self.resolution, self.resolution, 3, dtype=torch.float32, device=export_device)

        # Warm-up once to avoid tracer complaining about mutated state during export.
        with torch.no_grad():
            _ = wrapper(dummy)

        # DFM 推理端固定使用 'in_face:0' 作为输入名。
        #原版 DFL(tf2onnx) 导出也使用带 ':0' 的张量名：
        #   input_names  = ['in_face:0']
        #   output_names = ['out_face_mask:0','out_celeb_face:0','out_celeb_face_mask:0']
        # 为保持兼容性，这里仅对 ONNX 的 I/O 命名对齐，不改变导出内容。
        export_kwargs = dict(
            input_names=['in_face:0'],
            output_names=['out_face_mask:0', 'out_celeb_face:0', 'out_celeb_face_mask:0'],
            dynamic_axes={
                'in_face:0': {0: 'batch'},
                'out_face_mask:0': {0: 'batch'},
                'out_celeb_face:0': {0: 'batch'},
                'out_celeb_face_mask:0': {0: 'batch'},
            },
            opset_version=20 if use_fp16_export else 12,
        )

        # Torch 2.5+ 默认可能走 dynamo 导出（依赖 onnxscript）；强制 legacy exporter 以提升稳定性。
        try:
            torch.onnx.export(
                wrapper,
                dummy,
                output_path,
                dynamo=False,
                **export_kwargs,
            )
        except TypeError:
            torch.onnx.export(
                wrapper,
                dummy,
                output_path,
                **export_kwargs,
            )

    def _build_merge_fns(self):
        # merge 在推理时用 warped_dst -> pred_src_dst + masks
        pass

    # --- core forward helpers ---
    def _forward_df(self, warped_src, warped_dst, need_swap=True, need_swap_ng=True,
                    target_src=None, target_dst=None, in_srcm=None, in_dstm=None):
        _dbg = os.environ.get("DFL_DEBUG_NAN")
        def _chk(tag, t):
            if not _dbg or not torch.is_tensor(t) or not t.is_floating_point():
                return t
            _f = torch.isfinite(t)
            io.log_info("[NAN] %-16s dtype=%-14s finite=%-5s max=%10.4g nan=%d"
                        % (tag, str(t.dtype), bool(_f.all()),
                           float(t[_f].abs().max()) if _f.any() else float("inf"),
                           int((~_f).sum())))
            return t

        _chk("warped_src", warped_src)
        if os.environ.get("DFL_DEBUG_NAN") == "2":
            _hs = []
            def _mkh(nm):
                def _h(mod, ip, op):
                    o = op[0] if isinstance(op, (tuple, list)) else op
                    if torch.is_tensor(o) and o.is_floating_point() and not torch.isfinite(o).all():
                        _f = torch.isfinite(o)
                        io.log_info("[NAN2] %-22s %-12s finite=False max=%.4g nan=%d"
                                    % (nm, str(o.dtype),
                                       float(o[_f].abs().max()) if _f.any() else float("inf"),
                                       int((~_f).sum())))
                return _h
            for _lay in self.encoder.get_layers():
                _nm = getattr(_lay, "name", type(_lay).__name__)
                for _sub in _lay.modules():
                    _hs.append(_sub.register_forward_hook(_mkh(_nm)))
            _e, _sk_src = self._encode_with_skips(warped_src)
            for _h in _hs:
                _h.remove()
            _e = _chk("encoder(src)", _e)
        else:
            _e, _sk_src = self._encode_with_skips(warped_src)
            _e = _chk("encoder(src)", _e)
        src_code = _chk("inter(enc)", self.inter(_e))
        _chk("warped_dst", warped_dst)
        _e2, _sk_dst = self._encode_with_skips(warped_dst)
        _e2 = _chk("encoder(dst)", _e2)
        dst_code = _chk("inter(enc2)", self.inter(_e2))

        # skip 注入：decoder_src 用在 src 重建（src 浅层）& 换脸（dst 浅层＝目标图颜色）；
        # decoder_dst 用 dst 浅层。detail 头接在各自 decoder 的输出之后。
        _fs_s = self._skip_delta(getattr(self, 'skip_src', None), _sk_src)
        _fs_d = self._skip_delta(getattr(self, 'skip_src', None), _sk_dst)
        _fd_d = self._skip_delta(getattr(self, 'skip_dst', None), _sk_dst)
        _ds = getattr(self, 'detail_src', None)
        _dd = getattr(self, 'detail_dst', None)
        pred_src_src, pred_src_srcm, _fs_s_feat = self.decoder_src(src_code, _fs_s, return_feat=True)
        pred_src_src_pre = pred_src_src          # 增强前（decoder 原始输出）
        if getattr(self, 'mask_unet_enabled', False):
            pred_src_srcm = self._mask_unet_predict('src', pred_src_src_pre, pred_src_srcm, img_in=warped_src)
        _delta_s = (self._detail_delta(target_src if target_src is not None else warped_src,
                                       pred_src_src_pre, pred_src_srcm)
                    if _ds is not None else None)
        pred_src_src = self._detail(_ds, pred_src_src, pred_src_srcm, _fs_s_feat, _delta_s)
        _f_src = getattr(self, 'fusion_src', None)
        _f_dst = getattr(self, 'fusion_dst', None)
        pred_src_src_inner = pred_src_src
        pred_src_src, pred_src_srcm = self._fusion_apply(
            _f_src, pred_src_src, warped_src, pred_src_srcm, _fs_s_feat, input_mask=in_srcm)
        _flow_src = self._fusion_flow(_f_src)
        _align_src = self._fusion_align(_f_src)
        pred_dst_dst, pred_dst_dstm, _fd_d_feat = self.decoder_dst(dst_code, _fd_d, return_feat=True)
        pred_dst_dst_pre = pred_dst_dst
        if getattr(self, 'mask_unet_enabled', False):
            pred_dst_dstm = self._mask_unet_predict('dst', pred_dst_dst_pre, pred_dst_dstm, img_in=warped_dst)
        _delta_d = (self._detail_delta(target_dst if target_dst is not None else warped_dst,
                                       pred_dst_dst_pre, pred_dst_dstm)
                    if _dd is not None else None)
        pred_dst_dst = self._detail(_dd, pred_dst_dst, pred_dst_dstm, _fd_d_feat, _delta_d)
        pred_dst_dst_inner = pred_dst_dst
        pred_dst_dst, pred_dst_dstm = self._fusion_apply(
            _f_dst, pred_dst_dst, warped_dst, pred_dst_dstm, _fd_d_feat, input_mask=in_dstm)
        _flow_dst = self._fusion_flow(_f_dst)
        _align_dst = self._fusion_align(_f_dst)
        # 换脸输出（pred_src_dst / _no_code_grad）只被 face_style / bg_style 使用。
        # 两个 style 都为 0 时（默认配置）任何 loss 都不会读它们 —— 属于纯死算，
        # 每步白跑两次 decoder 前向。按需计算可省掉约一半解码器前向。
        if need_swap:
            pred_src_dst, pred_src_dstm, _swp_feat = self.decoder_src(dst_code, _fs_d, return_feat=True)
            pred_src_dst_pre = pred_src_dst
            if getattr(self, 'mask_unet_enabled', False):
                pred_src_dstm = self._mask_unet_predict('src', pred_src_dst_pre, pred_src_dstm, img_in=warped_dst)
            pred_src_dst = self._detail(_ds, pred_src_dst, pred_src_dstm, _swp_feat, _delta_d)
            pred_src_dst_inner = pred_src_dst
            pred_src_dst, pred_src_dstm = self._fusion_apply(
                _f_src, pred_src_dst, warped_dst, pred_src_dstm, _swp_feat,
                input_mask=pred_dst_dstm, combine_mask=True)
            self._fusion_align(_f_src)
        else:
            pred_src_dst, pred_src_dstm = None, None
            pred_src_dst_pre = None
            pred_src_dst_inner = None
        if need_swap_ng:
            _fs_det = self._skip_delta(getattr(self, 'skip_src', None), _sk_dst, detach=True)
            pred_src_dst_no_code_grad, _sdng_m, _ng_feat = self.decoder_src(dst_code.detach(), _fs_det, return_feat=True)
            if getattr(self, 'mask_unet_enabled', False):
                _sdng_m = self._mask_unet_predict('src', pred_src_dst_no_code_grad, _sdng_m, img_in=warped_dst)
            pred_src_dst_no_code_grad = self._detail(_ds, pred_src_dst_no_code_grad, _sdng_m, _ng_feat, _delta_d)
            pred_src_dst_no_code_grad, _sdng_m = self._fusion_apply(
                _f_src, pred_src_dst_no_code_grad, warped_dst, _sdng_m, _ng_feat,
                input_mask=pred_dst_dstm, combine_mask=True)
            self._fusion_align(_f_src)
        else:
            pred_src_dst_no_code_grad = None

        return {
            'src_code': src_code,
            'dst_code': dst_code,
            'pred_src_src': pred_src_src,
            'pred_src_srcm': pred_src_srcm,
            'pred_dst_dst': pred_dst_dst,
            'pred_dst_dstm': pred_dst_dstm,
            'pred_src_dst': pred_src_dst,
            'pred_src_dstm': pred_src_dstm,
            'pred_src_dst_no_code_grad': pred_src_dst_no_code_grad,
            # 增强前（DetailHead 之前）的 decoder 原始输出，供 detail_pre 监督用
            'pred_src_src_pre': pred_src_src_pre,
            'pred_dst_dst_pre': pred_dst_dst_pre,
            'pred_src_dst_pre': pred_src_dst_pre,
            'pred_src_src_inner': pred_src_src_inner,
            'pred_dst_dst_inner': pred_dst_dst_inner,
            'pred_src_dst_inner': pred_src_dst_inner,
            'input_src': warped_src,
            'input_dst': warped_dst,
            'flow_src': _flow_src,
            'flow_dst': _flow_dst,
            'align_src': _align_src,
            'align_dst': _align_dst,
        }

    def _forward_df_src_only(self, warped_src, target_src=None, in_srcm=None):
        """冻结 decoder_dst 时的训练前向：只跑 src 分支（encoder+inter+decoder_src），
        完全跳过 dst 前向，反向也只经过 src 分支（真正提速）。预览走 AE_view 不受影响。"""
        _e, _sk = self._encode_with_skips(warped_src)
        src_code = self.inter(_e)
        _sa = self._skip_delta(getattr(self, 'skip_src', None), _sk)
        pred_src_src, pred_src_srcm, _sa_feat = self.decoder_src(src_code, _sa, return_feat=True)
        pred_src_src_pre = pred_src_src
        if getattr(self, 'mask_unet_enabled', False):
            pred_src_srcm = self._mask_unet_predict('src', pred_src_src_pre, pred_src_srcm, img_in=warped_src)
        _dh_s = getattr(self, 'detail_src', None)
        _delta_s = (self._detail_delta(target_src if target_src is not None else warped_src,
                                       pred_src_src_pre, pred_src_srcm)
                    if _dh_s is not None else None)
        pred_src_src = self._detail(_dh_s, pred_src_src, pred_src_srcm, _sa_feat, _delta_s)
        _f_src_only = getattr(self, 'fusion_src', None)
        pred_src_src_inner = pred_src_src
        pred_src_src, pred_src_srcm = self._fusion_apply(
            _f_src_only, pred_src_src, warped_src, pred_src_srcm, _sa_feat, input_mask=in_srcm)
        _flow_src = self._fusion_flow(_f_src_only)
        _align_src = self._fusion_align(_f_src_only)
        return {
            'src_code': src_code,
            'pred_src_src': pred_src_src,
            'pred_src_srcm': pred_src_srcm,
            'pred_src_src_pre': pred_src_src_pre,
            'pred_src_src_inner': pred_src_src_inner,
            'input_src': warped_src,
            'flow_src': _flow_src,
            'align_src': _align_src,
        }

    def _forward_dst_only(self, warped_dst, target_dst=None, in_dstm=None):
        """只跑 dst 分支（DFL_SPLIT_BRANCH 用）。

        拆两支路的目的是**错开激活峰值**：原来一次前向把 src 和 dst 都算完再
        统一 backward，两条支路的激活只能同时活着，峰值 = A 全部 + B 全部。
        拆成「前向A→backwardA→前向B→backwardB」后峰值只剩一条支路，理论 -50%。

        DF 架构里 decoder_src / decoder_dst 是两组权重，所以这里用 decoder_dst；
        LIAE 里两个分支共用一个 decoder，见下面分支。
        """
        _e, _sk = self._encode_with_skips(warped_dst)
        if 'df' in self.archi_type:
            dst_code = self.inter(_e)
            _sd = self._skip_delta(getattr(self, 'skip_dst', None), _sk)
            pred_dst_dst, pred_dst_dstm, _sd_feat = self.decoder_dst(dst_code, _sd, return_feat=True)
            pred_dst_dst_pre = pred_dst_dst
            if getattr(self, 'mask_unet_enabled', False):
                pred_dst_dstm = self._mask_unet_predict('dst', pred_dst_dst_pre, pred_dst_dstm, img_in=warped_dst)
            _dh_d = getattr(self, 'detail_dst', None)
            _delta_d = (self._detail_delta(target_dst if target_dst is not None else warped_dst,
                                           pred_dst_dst_pre, pred_dst_dstm)
                        if _dh_d is not None else None)
            pred_dst_dst = self._detail(_dh_d, pred_dst_dst, pred_dst_dstm, _sd_feat, _delta_d)
            pred_dst_dst_inner = pred_dst_dst
            _f_dst_only = getattr(self, 'fusion_dst', None)
            pred_dst_dst, pred_dst_dstm = self._fusion_apply(
                _f_dst_only, pred_dst_dst, warped_dst, pred_dst_dstm, _sd_feat, input_mask=in_dstm)
            _flow_dst = self._fusion_flow(_f_dst_only)
            _align_dst = self._fusion_align(_f_dst_only)
        else:
            # LIAE：decoder 输入是 [inter_B(code), inter_AB(code)] 拼起来，
            # 但单独跑 dst 时我们只需要 dst→dst 那一路，用 inter_AB 的输出拼自己。
            dst_code = _e
            _ab = self.inter_AB(dst_code)
            _b = self.inter_B(dst_code)
            _sf = self._skip_delta(getattr(self, 'skip_fuse', None), _sk)
            pred_dst_dst, pred_dst_dstm, _l_feat = self.decoder(torch.cat([_b, _ab], 1), _sf, return_feat=True)
            pred_dst_dst_pre = pred_dst_dst
            if getattr(self, 'mask_unet_enabled', False):
                pred_dst_dstm = self._mask_unet_predict('dst', pred_dst_dst_pre, pred_dst_dstm, img_in=warped_dst)
            _dh_d = getattr(self, 'detail_head', None)
            _delta_d = (self._detail_delta(target_dst if target_dst is not None else warped_dst,
                                           pred_dst_dst_pre, pred_dst_dstm)
                        if _dh_d is not None else None)
            pred_dst_dst = self._detail(_dh_d, pred_dst_dst, pred_dst_dstm, _l_feat, _delta_d)
            pred_dst_dst_inner = pred_dst_dst
            _f_dst_only = getattr(self, 'fusion_head', None)
            pred_dst_dst, pred_dst_dstm = self._fusion_apply(
                _f_dst_only, pred_dst_dst, warped_dst, pred_dst_dstm, _l_feat, input_mask=in_dstm)
            _flow_dst = self._fusion_flow(_f_dst_only)
            _align_dst = self._fusion_align(_f_dst_only)
        return {
            'dst_code': dst_code,
            'pred_dst_dst': pred_dst_dst,
            'pred_dst_dstm': pred_dst_dstm,
            'pred_dst_dst_pre': pred_dst_dst_pre,
            'pred_dst_dst_inner': pred_dst_dst_inner,
            'input_dst': warped_dst,
            'flow_dst': _flow_dst,
            'align_dst': _align_dst,
        }

    def _forward_liae(self, warped_src, warped_dst, need_swap=True, need_swap_ng=True,
                      target_src=None, target_dst=None, in_srcm=None, in_dstm=None):
        _dbg = os.environ.get("DFL_DEBUG_NAN")
        if _dbg:
            for _n, _t in (("warped_src", warped_src), ("warped_dst", warped_dst)):
                if torch.is_tensor(_t) and _t.is_floating_point() and not torch.isfinite(_t).all():
                    io.log_info("[NAN] 输入 %s 就含非有限值 (max=%.3g)" % (_n, float(_t[torch.isfinite(_t)].abs().max()) if torch.isfinite(_t).any() else float("inf")))

        src_code, _sk_src = self._encode_with_skips(warped_src)
        if _dbg:
            _f = torch.isfinite(src_code)
            io.log_info("[NAN] encoder 输出: dtype=%s finite=%s max=%.4g"
                        % (src_code.dtype, bool(_f.all()),
                           float(src_code[_f].abs().max()) if _f.any() else float("inf")))
        src_inter_ab = self.inter_AB(src_code)
        if _dbg:
            _f = torch.isfinite(src_inter_ab)
            io.log_info("[NAN] inter_AB 输出: dtype=%s finite=%s max=%.4g"
                        % (src_inter_ab.dtype, bool(_f.all()),
                           float(src_inter_ab[_f].abs().max()) if _f.any() else float("inf")))
        src_code_cat = torch.cat([src_inter_ab, src_inter_ab], dim=1)

        dst_code, _sk_dst = self._encode_with_skips(warped_dst)
        dst_inter_b = self.inter_B(dst_code)
        dst_inter_ab = self.inter_AB(dst_code)
        dst_code_cat = torch.cat([dst_inter_b, dst_inter_ab], dim=1)

        src_dst_code_cat = torch.cat([dst_inter_ab, dst_inter_ab], dim=1)

        _fh = getattr(self, 'detail_head', None)
        _fs_s = self._skip_delta(getattr(self, 'skip_fuse', None), _sk_src)
        _fs_d = self._skip_delta(getattr(self, 'skip_fuse', None), _sk_dst)
        pred_src_src, pred_src_srcm, _f_s_feat = self.decoder(src_code_cat, _fs_s, return_feat=True)
        pred_src_src_pre = pred_src_src
        if getattr(self, 'mask_unet_enabled', False):
            pred_src_srcm = self._mask_unet_predict('src', pred_src_src_pre, pred_src_srcm, img_in=warped_src)
        _delta_s = (self._detail_delta(target_src if target_src is not None else warped_src,
                                       pred_src_src_pre, pred_src_srcm)
                    if _fh is not None else None)
        pred_src_src = self._detail(_fh, pred_src_src, pred_src_srcm, _f_s_feat, _delta_s)
        _f_fu = getattr(self, 'fusion_head', None)
        pred_src_src_inner = pred_src_src
        pred_src_src, pred_src_srcm = self._fusion_apply(
            _f_fu, pred_src_src, warped_src, pred_src_srcm, _f_s_feat, input_mask=in_srcm)
        _flow_src_l = self._fusion_flow(_f_fu)
        _align_src_l = self._fusion_align(_f_fu)
        pred_dst_dst, pred_dst_dstm, _f_d_feat = self.decoder(dst_code_cat, _fs_d, return_feat=True)
        pred_dst_dst_pre = pred_dst_dst
        if getattr(self, 'mask_unet_enabled', False):
            pred_dst_dstm = self._mask_unet_predict('dst', pred_dst_dst_pre, pred_dst_dstm, img_in=warped_dst)
        _delta_d = (self._detail_delta(target_dst if target_dst is not None else warped_dst,
                                       pred_dst_dst_pre, pred_dst_dstm)
                    if _fh is not None else None)
        pred_dst_dst = self._detail(_fh, pred_dst_dst, pred_dst_dstm, _f_d_feat, _delta_d)
        pred_dst_dst_inner = pred_dst_dst
        pred_dst_dst, pred_dst_dstm = self._fusion_apply(
            _f_fu, pred_dst_dst, warped_dst, pred_dst_dstm, _f_d_feat, input_mask=in_dstm)
        _flow_dst_l = self._fusion_flow(_f_fu)
        _align_dst_l = self._fusion_align(_f_fu)
        # 同 _forward_df：只在 face_style / bg_style 需要时才计算换脸输出
        if need_swap:
            pred_src_dst, pred_src_dstm, _f_swp_feat = self.decoder(src_dst_code_cat, _fs_d, return_feat=True)
            pred_src_dst_pre = pred_src_dst
            if getattr(self, 'mask_unet_enabled', False):
                pred_src_dstm = self._mask_unet_predict('src', pred_src_dst_pre, pred_src_dstm, img_in=warped_dst)
            pred_src_dst = self._detail(_fh, pred_src_dst, pred_src_dstm, _f_swp_feat, _delta_d)
            pred_src_dst_inner = pred_src_dst
            pred_src_dst, pred_src_dstm = self._fusion_apply(
                _f_fu, pred_src_dst, warped_dst, pred_src_dstm, _f_swp_feat,
                input_mask=pred_dst_dstm, combine_mask=True)
            self._fusion_align(_f_fu)
        else:
            pred_src_dst, pred_src_dstm = None, None
            pred_src_dst_pre = None
            pred_src_dst_inner = None
        if need_swap_ng:
            _fs_det = self._skip_delta(getattr(self, 'skip_fuse', None), _sk_dst, detach=True)
            pred_src_dst_no_code_grad, _ng_m, _f_ng_feat = self.decoder(src_dst_code_cat.detach(), _fs_det, return_feat=True)
            if getattr(self, 'mask_unet_enabled', False):
                _ng_m = self._mask_unet_predict('src', pred_src_dst_no_code_grad, _ng_m, img_in=warped_dst)
            pred_src_dst_no_code_grad = self._detail(_fh, pred_src_dst_no_code_grad, _ng_m, _f_ng_feat, _delta_d)
            pred_src_dst_no_code_grad, _ng_m = self._fusion_apply(
                _f_fu, pred_src_dst_no_code_grad, warped_dst, _ng_m, _f_ng_feat,
                input_mask=pred_dst_dstm, combine_mask=True)
            self._fusion_align(_f_fu)
        else:
            pred_src_dst_no_code_grad = None

        return {
            'src_code': src_code_cat,
            'dst_code': dst_code_cat,
            'pred_src_src': pred_src_src,
            'pred_src_srcm': pred_src_srcm,
            'pred_dst_dst': pred_dst_dst,
            'pred_dst_dstm': pred_dst_dstm,
            'pred_src_dst': pred_src_dst,
            'pred_src_dstm': pred_src_dstm,
            'pred_src_dst_no_code_grad': pred_src_dst_no_code_grad,
            'pred_src_src_pre': pred_src_src_pre,
            'pred_dst_dst_pre': pred_dst_dst_pre,
            'pred_src_dst_pre': pred_src_dst_pre,
            'pred_src_src_inner': pred_src_src_inner,
            'pred_dst_dst_inner': pred_dst_dst_inner,
            'pred_src_dst_inner': pred_src_dst_inner,
            'input_src': warped_src,
            'input_dst': warped_dst,
            'flow_src': _flow_src_l,
            'flow_dst': _flow_dst_l,
            'align_src': _align_src_l,
            'align_dst': _align_dst_l,
        }

    # --- losses ---
    # --- 身份损失（ArcFace 当尺子，见文件头的 _arc_face）---

    def _id_power(self):
        """当前 ID loss 权重。options 里读（可热更新），环境变量优先（实验用）。"""
        if _ID_LOSS_W > 0.0:
            return _ID_LOSS_W
        try:
            return float(self.options.get("id_loss_power", 0.0) or 0.0)
        except Exception:
            return 0.0
    def _arc_embed(self, x):
        """[B,3,H,W] float（0..1、BGR）→ L2 归一化的 512 维。"""
        m = _arc_face(self.device)
        y = x.float().clamp(0.0, 1.0)
        if y.shape[-2] != 112 or y.shape[-1] != 112:
            y = F.interpolate(y, size=(112, 112), mode="bilinear", align_corners=False)
        y = y[:, [2, 1, 0], :, :] * 2.0 - 1.0     # BGR->RGB, [0,1]->[-1,1]
        e = m(y)
        return F.normalize(e, dim=1)

    def _id_loss(self, pred, ref, mask=None):
        """身份损失。pred / ref 都是 [B,3,H,W]、0~1、BGR。

        mask 非 None 时，先把脸框外压成中性灰 0.5 再送 ArcFace —— **跟随
        masked_training 的设置**：重建损失只看遮罩内，身份损失也应该只看遮罩内。

        不这么做的话，背景像素会一起参与身份特征：ArcFace 吃的是整张 112x112，
        反向时梯度均匀回传到所有像素，而背景在重建损失里没有任何约束（被 mask 挡住了），
        于是被 id loss 的梯度推成彩色块。实测开 id_loss_power 之后脸框外出现青绿色网格。
        """
        if mask is not None:
            _m = mask
            if _m.shape[-2:] != pred.shape[-2:]:
                _m = F.interpolate(_m, size=pred.shape[-2:], mode="bilinear",
                                   align_corners=False)
            if _m.shape[1] != pred.shape[1]:
                _m = _m.expand(-1, pred.shape[1], -1, -1)
            pred = pred * _m + (1.0 - _m) * 0.5
            ref = ref * _m + (1.0 - _m) * 0.5
        a = self._arc_embed(pred)
        with torch.no_grad():
            b = self._arc_embed(ref)
        return (1.0 - (a * b).sum(dim=1)).mean()

    def _em_split(self, em):
        """把「眼睛+嘴巴」合并掩码切成 (eyes, mouth)。

        对齐空间是按 landmarks 归一化的，所以上下两团之间必然有一段"谷"，
        取行投影在中段(35%~65%)的最小值位置当切点即可，不依赖 face_type / 姿态。
        """
        # 对齐空间里 眼睛≈0.36~0.46 / 嘴巴≈0.66~0.78，真正的"谷"在 0.46~0.66
        # 搜索区间必须收窄到这里；用 0.35 起搜会落到眼睛上缘，
        # 于是眼睛被划进下半区 -> 被当成嘴巴（这正是"眼睛显示成蓝色"的原因）。
        Hh = int(em.shape[-2])
        lo, hi = int(Hh * 0.50), max(int(Hh * 0.50) + 1, int(Hh * 0.70))
        #
        # ★ 切点**不再每步都算**。
        #
        # 原来这里每步对 src 和 dst 各做一次 torch.argmin(...).item()，
        # 那是 GPU→CPU 强制同步：要等前面所有 kernel 跑完才拿得到那个整数。
        # 416/bs2 上同步一次几十 ms，两步就是 40~60 ms —— 实测关掉
        # eyes_mouth_prio 能省 100 ms 左右，主要就是它（外加两次 em.clone 和一个额外 L1）。
        #
        # 而 cut 在对齐空间里几乎是常数（眼≈0.36~0.46，嘴≈0.66~0.78，谷在 0.5~0.7），
        # 每步用不同样本重算是没有意义的精度。改成每 50 步取一次，其它步用缓存值。
        _ec = getattr(self, '_em_cut_cache', None)
        _et = getattr(self, '_em_cut_tick', 0) + 1
        self._em_cut_tick = _et
        if _ec is None or (_et % 50) == 1:
            prof = em.sum(dim=(0, 1, 3))
            # 兜底：只在「眼、嘴两半都还剩像素」的切点里挑剖面最小的。
            # 仰头这类极端姿态的掩码整体偏上（>=0.5 的像素只到 0.55~0.64H），
            # argmin 会切到掩码下面 -> 嘴巴那半 0 像素（嘴眼优先对嘴失效、预览蓝框消失）。
            # 实测 4/aligned 758 张里有 6 张这样。
            _row = (em >= 0.5).to(torch.int32).sum(dim=(0, 1, 3))     # (H,)
            _cum = torch.cumsum(_row, 0)
            _pref = torch.cat([_cum[:1] * 0, _cum[:-1]])           # 行 < r 的像素数
            _tot = int(_cum[-1].item()) if _cum.numel() else 0
            _win = prof[lo:hi]
            _ok = (_pref[lo:hi] >= 50) & ((_tot - _pref[lo:hi]) >= 50)
            if bool(_ok.any().item()):
                _win = _win.masked_fill(~_ok, float('inf'))
            _ec = lo + int(torch.argmin(_win).item())
            self._em_cut_cache = _ec
        cut = _ec
        eyes = em.clone();  eyes[:, :, cut:, :] = 0
        mouth = em.clone(); mouth[:, :, :cut, :] = 0
        return eyes, mouth, cut

    @staticmethod
    def _scale_em_mask(m, k):
        """按系数 k 缩放嘴眼掩码的空间范围（1.0 不变；>1 膨胀；<1 腐蚀）。

        用 max_pool2d 实现形态学膨胀（-max_pool(-x) 即腐蚀），所以峰值为 1 不被改变，
        只有"边界往哪挪"在变 —— 正好就是惩罚范围。
        """
        k = float(k)
        if abs(k - 1.0) < 1e-6:
            return m
        px = abs(k - 1.0) * 8.0 * (m.shape[-1] / 256.0)   # 系数差 1.0 ≈ 256 分辨率下 8px
        r = max(1, int(round(px)))
        ker = 2 * r + 1
        if k > 1.0:
            return F.max_pool2d(m, kernel_size=ker, stride=1, padding=r)
        return -F.max_pool2d(-m, kernel_size=ker, stride=1, padding=r)

    def _get_fixed_D(self):
        """懒加载 weights/GAN 里的固定判别器。拿不到就返回 None（静默跳过）。

        只加载一次。D 是 eval + 全参数 requires_grad=False，绝不进优化器。
        """
        if getattr(self, '_fixed_D_tried', False):
            return getattr(self, '_fixed_D', None)
        self._fixed_D_tried = True
        self._fixed_D = None
        try:
            from core import fixed_discriminator as _fd
            dev = 'cuda' if torch.cuda.is_available() else 'cpu'
            D, meta = _fd.load_fixed_discriminator(device=dev)
            if D is not None:
                self._fixed_D = D
                io.log_info('[固定D] 已加载 weights/GAN：patch=%s dims=%s 参数量=%.2fM'
                            % (meta.get('patch_size'), meta.get('dims'),
                               sum(p.numel() for p in D.get_weights()) / 1e6))
            else:
                io.log_info('[固定D] weights/GAN 里没有可用的 GAN.pth 或 meta.json，跳过')
        except Exception as e:                             # noqa: BLE001
            io.log_info('[固定D] 加载失败，跳过：%s' % str(e)[:80])
        return self._fixed_D

    def _dst_only_losses(self, target_dst, target_dstm, fw):
        """只算 dst 支路的 loss（DFL_SPLIT_BRANCH 用）。

        严格复刻 _recon_losses 里 dst 那一半的每一项，顺序与系数都不能变 ——
        拆两支路的关键就是「合起来跟原来一模一样，只是不在同一时刻」。

        仅覆盖默认配置（masked_training / edge=0 / vgg=0 / em 关 / style 关 /
        id=0 / GAN=0 / 无偏色迁移），其余情况调用方不会走这条路。
        """
        pred_dst_dst = fw['pred_dst_dst']
        pred_dst_dstm = fw['pred_dst_dstm']
        resolution = self.resolution
        _parts = {}

        k_blur = max(1, resolution // 32)
        target_dstm_blur = nn.gaussian_blur(target_dstm, k_blur)
        target_dstm_blur = torch.clamp(target_dstm_blur, 0.0, 0.5) * 2.0
        target_dst_masked = target_dst * target_dstm_blur

        target_dst_masked_opt = target_dst_masked if self.masked_training else target_dst
        pred_dst_dst_masked_opt = (pred_dst_dst * target_dstm_blur
                                   if self.masked_training else pred_dst_dst)

        fs1 = max(1, int(resolution / 11.6))
        fs2 = max(1, int(resolution / 23.2))

        if _DSSIM_DUAL:
            v = nn.dssim_dual(target_dst_masked_opt, pred_dst_dst_masked_opt,
                              fs1, fs2, 5.0, 5.0, max_val=1.0)
            dst_loss = _parts.setdefault('dssim', v.mean(dim=[1, 2, 3]))
        else:
            _a = nn.dssim(target_dst_masked_opt, pred_dst_dst_masked_opt,
                          max_val=1.0, filter_size=fs1).mean(dim=[1, 2, 3])
            _b = nn.dssim(target_dst_masked_opt, pred_dst_dst_masked_opt,
                          max_val=1.0, filter_size=fs2).mean(dim=[1, 2, 3])
            dst_loss = 5.0 * _a + 5.0 * _b
            _parts['dssim'] = dst_loss

        _m = 10.0 * ((target_dst_masked_opt - pred_dst_dst_masked_opt) ** 2).mean(dim=[1, 2, 3])
        dst_loss = dst_loss + _m
        _parts['mse'] = _m

        if not (bool(self.options.get('freeze_decoder_mask', False))
                and not getattr(self, 'mask_unet_enabled', False)):
            _mm = 10.0 * ((target_dstm - pred_dst_dstm) ** 2).mean(dim=[1, 2, 3])
            dst_loss = dst_loss + _mm
            _parts['mask'] = _mm

        if float(getattr(self, 'fusion_power', 0.0) or 0.0) > 0.0:
            _fld = self._fusion_composite_loss(fw, 'pred_dst_dst', target_dst, target_dstm)
            if _fld is not None:
                dst_loss = dst_loss + _fld * float(self.fusion_power)
                _parts['fusion'] = _fld
        _ffp = float(getattr(self, 'fusion_flow_power', 0.0) or 0.0)
        if _ffp > 0.0:
            _frd = self._fusion_flow_reg_loss(fw.get('flow_dst'))
            if _frd is not None:
                dst_loss = dst_loss + _frd * _ffp
                _parts['flow'] = _frd * _ffp
        _fmp = float(getattr(self, 'fusion_mask_power', 0.0) or 0.0)
        if _fmp > 0.0:
            _mad = self._fusion_mask_align_loss(fw.get('align_dst'), pred_dst_dstm.detach())
            if _mad is not None:
                dst_loss = dst_loss + _mad * _fmp
                _parts['fmask'] = _mad * _fmp

        _zero = torch.tensor(0.0, device=self.device)
        return dst_loss, _zero, _zero, _parts

    def _recon_losses(self, target_src, target_dst, target_srcm, target_dstm, target_srcm_em, target_dstm_em, fw, skip_dst=False):
        resolution = self.resolution

        pred_src_src = fw['pred_src_src']
        pred_src_srcm = fw['pred_src_srcm']
        if skip_dst:
            pred_dst_dst = pred_dst_dstm = None
            pred_src_dst = pred_src_dstm = None
            pred_src_dst_no_code_grad = None
        else:
            pred_dst_dst = fw['pred_dst_dst']
            pred_dst_dstm = fw['pred_dst_dstm']
            pred_src_dst = fw['pred_src_dst']
            pred_src_dstm = fw['pred_src_dstm']
            pred_src_dst_no_code_grad = fw['pred_src_dst_no_code_grad']

        # 随机偏色：先把预测的**全局色彩**迁移到目标 C 的色彩分布，再做比较。
        # 效果：全局色彩被中性化 —— 输入色彩异常不会导致解码异常，
        # 同时也不强迫模型收敛到某种固定光照（数据集光照不一致时更稳）。
        _cc_alg = getattr(self, 'random_color_alg', 'none')
        if _cc_alg in ('rct', 'mt', 'lct'):
            # 传脸部遮罩：全图统计会被背景/头发带偏（脸只占一部分）
            pred_src_src = nn.color_transfer_torch(_cc_alg, pred_src_src, target_src, mask=target_srcm)
            if pred_dst_dst is not None:
                pred_dst_dst = nn.color_transfer_torch(_cc_alg, pred_dst_dst, target_dst, mask=target_dstm)

        # mask blur
        k_blur = max(1, resolution // 32)
        target_srcm_blur = nn.gaussian_blur(target_srcm, k_blur)
        target_srcm_blur = torch.clamp(target_srcm_blur, 0.0, 0.5) * 2.0
        target_srcm_anti_blur = 1.0 - target_srcm_blur

        target_dstm_blur = nn.gaussian_blur(target_dstm, k_blur)
        target_dstm_blur = torch.clamp(target_dstm_blur, 0.0, 0.5) * 2.0

        # Match original SAEHD behavior (uses target_srcm_blur here)
        style_mask_blur = target_srcm_blur.detach()
        style_mask_blur = torch.clamp(style_mask_blur, 0.0, 1.0)
        style_mask_anti_blur = 1.0 - style_mask_blur

        target_dst_masked = target_dst * target_dstm_blur

        target_src_anti_masked = target_src * target_srcm_anti_blur
        pred_src_src_anti_masked = pred_src_src * target_srcm_anti_blur

        target_src_masked_opt = target_src * target_srcm_blur if self.masked_training else target_src
        target_dst_masked_opt = target_dst_masked if self.masked_training else target_dst
        pred_src_src_masked_opt = pred_src_src * target_srcm_blur if self.masked_training else pred_src_src
        # 注意这里是 pred 侧的回退：masked_training 关闭时要退回**预测**。
        # 写成 target_dst 会让 dst 的 DSSIM/MSE 恒等于 dssim(t,t)=0，
        # dst 支路只剩遮罩损失在学 —— 不报错，只是悄悄不训练。
        pred_dst_dst_masked_opt = (pred_dst_dst * target_dstm_blur
                                   if (self.masked_training and not skip_dst)
                                   else (pred_dst_dst if not skip_dst else target_dst))

        def dssim_loss(a, b, fs, w):
            v = nn.dssim(a, b, max_val=1.0, filter_size=fs)
            return float(w) * v.mean(dim=[1, 2, 3])

        def dssim_dual_loss(a, b, fs_big, fs_small, w_big, w_small):
            # 只在 _ssim_map 的 sigma 固定 1.5 时等价（见 ops.dssim_dual 的说明）。
            v = nn.dssim_dual(a, b, fs_big, fs_small, float(w_big), float(w_small), max_val=1.0)
            return v.mean(dim=[1, 2, 3])

        def mse(a, b, w):
            return float(w) * ((a - b) ** 2).mean(dim=[1, 2, 3])

        def l1(a, b, w):
            return float(w) * (a - b).abs().mean(dim=[1, 2, 3])

        fs1 = max(1, int(resolution / 11.6))
        fs2 = max(1, int(resolution / 23.2))

        # ---- 逐项记录损失分量（供前端分曲线显示）----
        # 以前只返回 src_loss / dst_loss 聚合值，界面只有一条总和曲线，
        # 无法判断「这一版变差是因为重建、ID、还是 VGG」。这里逐项记下来，
        # 经 onTrainOneIter -> loss_history 的额外列送到前端。
        # 保留 per-sample 向量（不在此 mean），由上层统一降维；开销可忽略。
        _parts = {}

        def _p(name, val):
            try:
                _parts[name] = _parts.get(name, 0) + val
            except Exception:                              # noqa: BLE001
                pass
            return val


        if resolution < 256:
            src_loss = _p('dssim', dssim_loss(target_src_masked_opt, pred_src_src_masked_opt, fs1, 10))
            dst_loss = dssim_loss(target_dst_masked_opt, pred_dst_dst_masked_opt, fs1, 10) if not skip_dst else torch.zeros_like(src_loss)
        elif _DSSIM_DUAL:
            # ★ 两档窗口合并成一次卷积链。
            #
            # _ssim_map 的 sigma 硬编码 1.5，fs 只改窗口大小 —— 而 sigma=1.5 的高斯
            # 在 |d|>8 处权重总和只有 8e-9，所以 dssim(35) ≈ dssim(17) 的中心裁剪均值
            # （实测相对差 1.85e-5）。原来 5*dssim(35) + 5*dssim(17) 本质是同一个量
            # 乘 10，却付了两条完整卷积链：每步 src/dst 各两条 = 4 条。
            #
            # 实测 loss 段 125.1 → 61.9 ms/步，loss 计算图峰值 1458 → 869 MiB，
            # loss 数值相对差 3.3e-5（梯度等价）。
            #
            # 回退：DFL_DSSIM_DUAL=0。
            if skip_dst:
                src_loss = _p('dssim', dssim_dual_loss(
                    target_src_masked_opt, pred_src_src_masked_opt, fs1, fs2, 5, 5))
                dst_loss = torch.zeros_like(src_loss)
            elif not _DSSIM_BATCH:
                # 回退路径（DFL_DSSIM_BATCH=0），两条链分开算，供 A/B 用。
                src_loss = _p('dssim', dssim_dual_loss(
                    target_src_masked_opt, pred_src_src_masked_opt, fs1, fs2, 5, 5))
                dst_loss = dssim_dual_loss(
                    target_dst_masked_opt, pred_dst_dst_masked_opt, fs1, fs2, 5, 5)
            else:
                # src/dst 两条链合并成一次 batched 调用。
                #
                #   SSIM 的每个算子都是**逐样本独立**的（归约只有 dim=[1,2,3]，
                #   不跨样本），所以把两组 (a,b) 在 batch 维拼起来算一次，
                #   结果与分开算等价，节点数减半：
                #     单链 ≈ 34 fwd + 30 bwd kernel，两条 128 → 合并后 ≈ 66；
                #     节点数 164 → 84（-49%）。
                #   而且这两条链的中间张量本来就同时活在反传图里
                #   （backward 统一在最后），分开算既没省显存也没省别的。
                #
                # ★ 实测：**没有提速**（res256/bs4，12 步中位）
                #     separate 133 ms  前向+损失 50 ms
                #     batched  133 ms  前向+损失 50 ms
                #   说明这套配置是 GPU 算力受限，不是下发/分配受限 ——
                #   少发一半 kernel 并不会少算一个 FLOP。
                #   保留这段是因为它梯度逐位相同、代码更简洁，别指望提速。
                _N = pred_src_src_masked_opt.shape[0]
                _a2 = torch.cat([target_src_masked_opt, target_dst_masked_opt], 0)
                _b2 = torch.cat([pred_src_src_masked_opt, pred_dst_dst_masked_opt], 0)
                _v = dssim_dual_loss(_a2, _b2, fs1, fs2, 5, 5)
                src_loss = _p('dssim', _v[:_N])
                dst_loss = _v[_N:]
        else:
            src_loss = _p('dssim', dssim_loss(target_src_masked_opt, pred_src_src_masked_opt, fs1, 5) + dssim_loss(
                target_src_masked_opt, pred_src_src_masked_opt, fs2, 5
            ))
            dst_loss = (dssim_loss(target_dst_masked_opt, pred_dst_dst_masked_opt, fs1, 5) + dssim_loss(
                target_dst_masked_opt, pred_dst_dst_masked_opt, fs2, 5
            )) if not skip_dst else torch.zeros_like(src_loss)

        if skip_dst or not _DSSIM_BATCH:
            src_loss = src_loss + _p('mse', mse(target_src_masked_opt, pred_src_src_masked_opt, 10))
            if not skip_dst:
                dst_loss = dst_loss + mse(target_dst_masked_opt, pred_dst_dst_masked_opt, 10)
        else:
            # 复用上面那对 cat：mse 也从 2 次降成 1 次
            _m2 = ((_b2 - _a2) ** 2).mean(dim=[1, 2, 3]) * 10.0
            src_loss = src_loss + _p('mse', _m2[:_N])
            dst_loss = dst_loss + _m2[_N:]

        if self.eyes_mouth_prio:
            _ek = float(getattr(self, 'eyes_scale', 1.0) or 1.0)
            _mk = float(getattr(self, 'mouth_scale', 1.0) or 1.0)
            # 各自缩放后**裁回自己的半区**：否则系数>1 时膨胀会越过切点互相覆盖
            _es, _ms, _cs = self._em_split(target_srcm_em)
            _ed, _md, _cd = self._em_split(target_dstm_em)
            _a = self._scale_em_mask(_es, _ek); _a[:, :, _cs:, :] = 0
            _b = self._scale_em_mask(_ms, _mk); _b[:, :, :_cs, :] = 0
            _em_s = torch.clamp(_a + _b, 0.0, 1.0)
            _a = self._scale_em_mask(_ed, _ek); _a[:, :, _cd:, :] = 0
            _b = self._scale_em_mask(_md, _mk); _b[:, :, :_cd, :] = 0
            _em_d = torch.clamp(_a + _b, 0.0, 1.0)
            src_loss = src_loss + _p('em', l1(target_src * _em_s, pred_src_src * _em_s, 300))
            if not skip_dst:
                dst_loss = dst_loss + l1(target_dst * _em_d, pred_dst_dst * _em_d, 300)

        # 冻结遮罩解码器（freeze_decoder_mask）时遮罩分支权重已冻结 → 遮罩 MSE 对可训练
        # 参数不再产生梯度（encoder/inter 也冻结时更是纯白算）→ 直接不加这一项。
        # -m 后缀的遮罩由独立 MaskUNet 预测，仍照常算 mask loss。
        _mask_loss_on = not (bool(self.options.get('freeze_decoder_mask', False))
                             and not getattr(self, 'mask_unet_enabled', False))
        if _mask_loss_on:
            src_loss = src_loss + _p('mask', mse(target_srcm, pred_src_srcm, 10))
            if not skip_dst:
                dst_loss = dst_loss + mse(target_dstm, pred_dst_dstm, 10)

        if float(getattr(self, 'fusion_power', 0.0) or 0.0) > 0.0:
            _fls = self._fusion_composite_loss(fw, 'pred_src_src', target_src, target_srcm)
            if _fls is not None:
                src_loss = src_loss + _p('fusion', _fls * float(self.fusion_power))
            if not skip_dst:
                _fld = self._fusion_composite_loss(fw, 'pred_dst_dst', target_dst, target_dstm)
                if _fld is not None:
                    dst_loss = dst_loss + _p('fusion', _fld * float(self.fusion_power))
        _ffp = float(getattr(self, 'fusion_flow_power', 0.0) or 0.0)
        if _ffp > 0.0:
            _frs = self._fusion_flow_reg_loss(fw.get('flow_src'))
            if _frs is not None:
                src_loss = src_loss + _p('flow', _frs * _ffp)
            if not skip_dst:
                _frd = self._fusion_flow_reg_loss(fw.get('flow_dst'))
                if _frd is not None:
                    dst_loss = dst_loss + _p('flow', _frd * _ffp)
        _fmp = float(getattr(self, 'fusion_mask_power', 0.0) or 0.0)
        if _fmp > 0.0:
            _mas = self._fusion_mask_align_loss(fw.get('align_src'), pred_src_srcm.detach())
            if _mas is not None:
                src_loss = src_loss + _p('fmask', _mas * _fmp)
            if not skip_dst:
                _mad = self._fusion_mask_align_loss(fw.get('align_dst'), pred_dst_dstm.detach())
                if _mad is not None:
                    dst_loss = dst_loss + _p('fmask', _mad * _fmp)

        # ---- 细节全频 L1（-c 分支）：pred 与 target 的全部信息之差（不再只匹配高通） ----
        # 权重仍读 detail_hf_power（老键名兼容）。masked_training 开时只算遮罩内平均。
        # detail_pre_power：对「增强前」decoder 原始输出也加同样的全频 L1。
        _hf_w = float(getattr(self, 'detail_hf_power', 0.0) or 0.0)
        _pre_w = (0.0 if getattr(self, 'freeze_non_detail', False)
                  else float(getattr(self, 'detail_pre_power', 0.0) or 0.0))
        if _hf_w > 0.0 or _pre_w > 0.0:
            def _full_l1(pred_i, tgt_i, mask_i):
                d_all = (pred_i - tgt_i).abs().mean(dim=1)
                if not bool(getattr(self, 'masked_training', False)):
                    return d_all.mean(dim=[1, 2])
                m_i = mask_i
                if m_i.dim() == 4:
                    m_i = m_i[:, 0]
                m_i = m_i.clamp(0.0, 1.0)
                return (d_all * m_i).sum(dim=[1, 2]) / m_i.sum(dim=[1, 2]).clamp_min(1.0)

            if _hf_w > 0.0:
                src_loss = src_loss + _p('detail_hf', _full_l1(pred_src_src, target_src, target_srcm) * _hf_w)
                if not skip_dst:
                    dst_loss = dst_loss + _p('detail_hf', _full_l1(pred_dst_dst, target_dst, target_dstm) * _hf_w)
            if _pre_w > 0.0:
                _pre_s = fw.get('pred_src_src_pre') if isinstance(fw, dict) else None
                if _pre_s is not None:
                    src_loss = src_loss + _p('detail_pre', _full_l1(_pre_s, target_src, target_srcm) * _pre_w)
                if not skip_dst:
                    _pre_d = fw.get('pred_dst_dst_pre') if isinstance(fw, dict) else None
                    if _pre_d is not None:
                        dst_loss = dst_loss + _p('detail_pre', _full_l1(_pre_d, target_dst, target_dstm) * _pre_w)

        # ---- 边缘强化 ----
        # 用**模型自己的遮罩**把 pred 直接 overlay 合成回原图，再与原图比：
        #     comp = pred*m + tgt*(1-m)   ->   comp - tgt = m*(pred - tgt)
        # 所以误差被 m 加权，过渡带（0<m<1）上的颜色差会被专门惩罚 ——
        # 这正是「合成后人脸边缘硬边 / 边缘颜色不自然」的成因，也正好被它约束。
        # 注意：此处 pred 已经在上面做过 CT（rct/lct 档），与主 loss 处在同一色彩空间，
        # 因此不会和『色彩中性化』互相拆台 —— 三种偏色档下都成立。
        _edge_p = float(getattr(self, 'edge_enhance_power', 0.0) or 0.0)
        if _edge_p > 0.0:
            _comp_src = pred_src_src * pred_src_srcm + target_src * (1.0 - pred_src_srcm)
            src_loss = src_loss + _p('edge', mse(_comp_src, target_src, _edge_p))
            if not skip_dst and pred_dst_dst is not None:
                _comp_dst = pred_dst_dst * pred_dst_dstm + target_dst * (1.0 - pred_dst_dstm)
                dst_loss = dst_loss + mse(_comp_dst, target_dst, _edge_p)

        # VGG 感知损失（在全图未遮罩的 pred/target 上计算）
        vgg_perceptual_power = self.vgg_perceptual_power
        if vgg_perceptual_power > 0.0 and self.vgg_extractor is not None:
            vgg_weight = vgg_perceptual_power / 50.0  # 50=等权，100=2x，25=0.5x
            with torch.no_grad():
                target_src_vgg = self.vgg_extractor(target_src)
                if not skip_dst:
                    target_dst_vgg = self.vgg_extractor(target_dst)
            pred_src_vgg = self.vgg_extractor(pred_src_src)
            src_vgg_loss = sum(F.l1_loss(pf, tf) for pf, tf in zip(pred_src_vgg, target_src_vgg))
            src_loss = src_loss + _p('vgg', vgg_weight * src_vgg_loss)
            if not skip_dst:
                pred_dst_vgg = self.vgg_extractor(pred_dst_dst)
                dst_vgg_loss = sum(F.l1_loss(pf, tf) for pf, tf in zip(pred_dst_vgg, target_dst_vgg))
                dst_loss = dst_loss + vgg_weight * dst_vgg_loss

        # style losses
        face_style_power = float(self.options['face_style_power']) / 100.0
        bg_style_power = float(self.options['bg_style_power']) / 100.0

        extra_style_loss = torch.tensor(0.0, device=self.device)

        if face_style_power != 0.0 and not self.pretrain and not skip_dst:
            extra_style_loss = extra_style_loss + nn.style_loss(
                pred_src_dst_no_code_grad * pred_src_dstm.detach(),
                pred_dst_dst.detach() * pred_dst_dstm.detach(),
                gaussian_blur_radius=resolution // 8,
                loss_weight=10000.0 * face_style_power,
            )

        if bg_style_power != 0.0 and not self.pretrain and not skip_dst:
            target_dst_style_anti_masked = target_dst * style_mask_anti_blur
            psd_style_anti_masked = pred_src_dst * style_mask_anti_blur
            extra_style_loss = extra_style_loss + (
                10.0 * bg_style_power * nn.dssim(psd_style_anti_masked, target_dst_style_anti_masked, max_val=1.0, filter_size=fs1).mean()
            )
            extra_style_loss = extra_style_loss + (
                (10.0 * bg_style_power) * ((psd_style_anti_masked - target_dst_style_anti_masked) ** 2).mean()
            )

        # masked training extras with gan
        #
        # 抄自 iperov 的 Model.py:542-545，注释原文是
        #   「Minimal src-src-bg rec with total_variation_mse to suppress random bright dots from gan」
        # —— 他很清楚 GAN 会往**遮罩外**乱加东西，所以配了 0.02·MSE(遮罩外) 把它摁住，
        #   再加 1e-6·TV 摁随机亮点。
        #
        # ★ 触发条件原来只有 `self.gan_power != 0.0`，这在「只开默认 GAN」时是对的，
        #   但加了固定D 之后漏了一种情况：用户把 gan_power 设 0、只开 fixed_d_logit，
        #   对抗项生效而这条正则不生效 —— 等于只放不摁。
        #
        #   为什么这条对固定D 尤其重要：实测固定D 对**遮罩外纯黑区**的 logit 约 0.0025，
        #   σ(0.0025)=0.5，梯度 σ−1 = −0.499（接近满额）；而它对整张有脸的图饱和到 |z|≈218、
        #   梯度约 1e-10。所以固定D 的对抗力**几乎全落在遮罩外**：遮罩内梯度 5.4e-4、
        #   遮罩外 2.25e-3（实测，pred·mask 输入）。没有这条正则，生成器就往背景堆纹理，
        #   而且纹理沿判别器的下采样格排列（gan_patch_size=40 → 总 stride 16 → 416/16 = 26 px），
        #   视觉上就是规则的方格。
        _fd_logit_p = float(self.options.get('fixed_d_logit_power', 0.0) or 0.0)
        _fd_feat_p = float(self.options.get('fixed_d_feature_power', 0.0) or 0.0)
        _gan_like_on = (self.gan_power != 0.0) or (_fd_logit_p != 0.0) or (_fd_feat_p != 0.0)
        extra_masked_gan_loss = torch.tensor(0.0, device=self.device)
        if self.masked_training and _gan_like_on:
            extra_masked_gan_loss = extra_masked_gan_loss + 0.000001 * nn.total_variation_mse(pred_src_src)
            extra_masked_gan_loss = extra_masked_gan_loss + 0.02 * ((pred_src_src_anti_masked - target_src_anti_masked) ** 2).mean()

        # ---- 身份损失（DFL_ID_LOSS_W>0 才生效；默认 0 时与基线逐位一致）----
        if self._id_power() > 0.0 and not skip_dst:
            # 跟随 masked_training：开着就用同一份模糊遮罩（和重建损失一致），
            # 关着就退回整图比较（和改动前逐位一致）。
            _id_mask = target_srcm_blur if self.masked_training else None
            _l_id = self._id_loss(pred_src_src, target_src, mask=_id_mask)
            if _ID_LOSS_SWAP:
                _sw = fw.get("pred_src_dst") if isinstance(fw, dict) else None
                if _sw is not None:
                    # 换脸输出 decoder_src(dst_code) 的身份也贴 src —— 这条路径
                    # 在 SAEHD 原版训练里从来没被任何 loss 约束过。
                    # DFL_ID_LOSS_MODE=recon 时**只**约束重建，不碰这里。
                    _l_id = _l_id + self._id_loss(_sw, target_src, mask=_id_mask)
            src_loss = src_loss + _p('id', self._id_power() * _l_id)

        # ---- 固定判别器（权重永不更新，当作感知度量）----
        #
        # 权重约定在 <项目根>/weights/GAN/（GAN.pth + meta.json），见 core/fixed_discriminator.py。
        #
        # 两条路分开控制，默认都是 0（完全不影响现有行为）：
        #   fixed_d_feature_power  LPIPS 式特征匹配 —— 安全，推荐
        #   fixed_d_logit_power    直接对抗固定 D —— **会坍缩**：D 是常数时
        #      「不管输入都输出 D 最认可的那张图」就是最优解。只在很小权重下
        #      当纹理增强用，别当主目标。
        _fd_feat_p = float(self.options.get('fixed_d_feature_power', 0.0) or 0.0)
        _fd_logit_p = float(self.options.get('fixed_d_logit_power', 0.0) or 0.0)
        # ★ 不要写 `and not skip_dst` —— 那个标志的意思是「dst 支路不参与训练」，
        #   而这里的 **src 部分根本不依赖 dst**：
        #     · fixed_d_logit 只算 pred_src_src
        #     · fixed_d_feat 的 src 部分算 pred_src_src vs target_src
        #   以前把它们一起挡掉，导致「冻结 dst 解码器（freeze_decoder_dst）」时
        #   固定 GAN 整块不生效 —— 用户在这个模式下调 fixed_d_*_power 完全没反应。
        #   只有 dst 那两条（pred_dst_dst / target_dst）才该跟着 skip_dst 跳过。
        if _fd_feat_p != 0.0 or _fd_logit_p != 0.0:
            _fd = self._get_fixed_D()
            if _fd is not None:
                try:
                    if _fd_feat_p != 0.0:
                        # 记录的是**未加权的原始 loss**，不是乘过 power 的值。乘过之后界面上是 0.0006
                        # 这种数，根本看不出判别器在不在工作；原始值（训练里 0.01 量级、随机图 0.6）
                        # 才有诊断意义。power 自己知道，除一下就能反推加权量。
                        _fl = nn_fd.feature_loss(_fd, pred_src_src, target_src)
                        src_loss = src_loss + _fd_feat_p * _fl
                        _parts['fixed_d_feat'] = _parts.get('fixed_d_feat', 0.0) + float(_fl.detach())
                        # dst 支路：skip_dst 时 pred_dst_dst 根本没算（前向被 _forward_df_src_only
                        # 跳过了），所以这两条必须跟着跳过。
                        if not skip_dst:
                            _dl = nn_fd.feature_loss(_fd, pred_dst_dst, target_dst)
                            dst_loss = dst_loss + _fd_feat_p * _dl
                            _parts['fixed_d_feat_dst'] = _parts.get('fixed_d_feat_dst', 0.0) + float(_dl.detach())
                    if _fd_logit_p != 0.0:
                        # 同上：记原始 BCE(D(pred), 1)，和 gan_power 那条 g_gan 同构 ——
                        # 能直接对比「冻结的判别器有多容易被骗」vs「在训的判别器有多难骗」。
                        _gl = nn_fd.logit_bce(_fd, pred_src_src)
                        src_loss = src_loss + _fd_logit_p * _gl
                        _parts['fixed_d_logit'] = _parts.get('fixed_d_logit', 0.0) + float(_gl.detach())
                except Exception:                          # noqa: BLE001
                    pass

        _parts['style'] = extra_style_loss
        _parts['masked_gan'] = extra_masked_gan_loss
        return src_loss, dst_loss, extra_style_loss, extra_masked_gan_loss, _parts

    # ============================================================
    # 非有限梯度保护
    # ============================================================
    # 一次 NaN 就够毁掉整场训练：Adam/AdaBelief 把 NaN 写进 m/v 之后，此后每一步的
    # 更新都是 NaN，权重从那一刻起全废，只能回滚存档重跑。所以在 step() 之前先验一遍
    # 梯度 —— 发现任何非有限值就整步作废（先 zero_grad，再跳过 step）。
    #
    # 为什么用 _foreach_norm 而不是 isfinite(g).all()：后者要为每个张量启动一个 kernel、
    # 再 .item() 强制同步一次，几百个张量就是几百次 kernel 启动 + 一次同步；
    # _foreach_norm 把所有张量打包成一次调用，只回一组 0 维范数，
    # 最后对这几十个标量做一次 isfinite 就够了。
    # 它仍然要把全部梯度读一遍（读取量与一次 clipnorm 相当），所以只在 step 窗口结尾做一次。
    #
    # 数学依据：梯度里有 NaN/Inf 时 L2 范数必然是 NaN/Inf（NaN 会传染，Inf 不会被
    # 有限值救回来）；反过来只有「梯度本身极大但有限、平方和溢出 float32」这种极端情况
    # 会误报 —— 那种梯度本来也该跳过。
    @staticmethod
    def _grads_all_finite(params):
        grads = [p.grad for p in params if p.grad is not None]
        if not grads:
            return True
        try:
            norms = torch._foreach_norm(grads)
            return bool(torch.isfinite(torch.stack(norms)).all().item())
        except Exception:
            # 老版本 torch 没有 _foreach_norm，或梯度里有 sparse 张量：退回逐张量检查
            for g in grads:
                try:
                    if not bool(torch.isfinite(g).all().item()):
                        return False
                except Exception:
                    continue
            return True

    # ---------------- 精度辅助 ----------------

    @staticmethod
    def _opt_params(opt):
        """优化器管的参数列表。直接复用 precision.opt_params —— 不维护第二份副本。

        这里曾经自己写了一份「只认 param_groups」的版本，而本项目的 Adam 是自定义
        实现、只有 self.params。结果是：

          _opt_params(opt) -> []  （AttributeError 被 except 吞掉）
          _unscale_([], scale)     什么都不做  -> 梯度保持 scale 倍（fp16 下 65536x）
          grads_all_finite([])     返回 True   -> 溢出检查完全跳过
          opt.step()               用放大 65536 倍的梯度更新
        -> 权重直接爆成 inf/nan。fp32 时 _scale=1 看不出问题，一开 fp16 必炸。

        precision.opt_params 早就把两种接口都处理了（见那边的注释），
        以后只留一份，别再复制。
        """
        return precision.opt_params(opt)

    def _src_dst_params(self):
        return self._opt_params(self.src_dst_opt)

    def _d_code_params(self):
        return self._opt_params(getattr(self, "D_code_opt", None))

    def _d_src_dst_params(self):
        return self._opt_params(getattr(self, "D_src_dst_opt", None))

    def _maybe_degrade(self):
        """连续非有限步数超阈值就降一级精度，并说清为什么。

        只在训练期生效：导出/推理时降级没有意义，也不该改状态。
        """
        prec = getattr(self, "_prec", None)
        if prec is None or not prec.should_degrade():
            return
        old = prec.precision
        _streak = int(prec.nan_streak or 0)      # degrade() 会把它清零，先记下来
        if not prec.degrade():
            io.log_info("[精度] %s 下连续 %d 步出现非有限值，已经是最低档 FP32；"
                        "建议降低 lr 或开启 lr_warmup_steps。" % (old, _streak or 0))
            return
        # 降级后同步派生属性，archi/日志里读到的才是新值
        self.precision = prec.precision
        self.use_bf16 = (prec.precision == "bf16")
        self.use_fp16 = (prec.precision == "fp16")
        self.use_fp8 = (prec.precision == "fp8")
        msg = ("[精度] %s 下连续 %d 步出现非有限值 -> 自动降级到 %s。\n"
               "       常见原因：lr 太大、数据里有全黑/全白的脸、fp16 梯度下溢。"
               "降级后训练会继续，不用手动重启。" % (old, _streak, prec.precision))
        io.log_info(msg)

    def precision_stats(self):
        """给 WebUI / 日志用。"""
        prec = getattr(self, "_prec", None)
        return prec.stats() if prec is not None else {"precision": getattr(self, "precision", "?")}
    def _opt_step_with_nan_guard(self, opt, name):
        """step() 之前验一遍梯度：非有限就整步作废。返回 True 表示这一步被跳过。

        梯度累积：这个函数只在「本该 step 的那个窗口结尾」调用一次（本引擎每步都 step，
        所以就是每步一次）。一旦发现非有限，**整个窗口**的梯度一起丢掉 —— 半截坏梯度
        绝不能留着和新梯度累加后再 step。若存在累积计数器 _accum_i，这里一并归零，
        让下一个窗口从头开始（当前 SAEHD 没有梯度累积，getattr 取不到就跳过）。
        """
        # 默认关闭：实测每步扫一遍全部梯度要付 ~4% 的迭代时间（6.40 → 6.11 it/s），
        # 而 NaN 是偶发事件。需要时在 options 里设 nan_guard=True 再开。
        if not bool(self.options.get('nan_guard', False)):
            opt.step()
            return False
        if self._grads_all_finite(opt.params):
            opt.step()
            return False

        opt.zero_grad()
        if getattr(self, '_accum_i', None) is not None:
            self._accum_i = 0
        # 计数放在实例上而不是 options 里：options 会被写进 data.dat，
        # 这种运行期计数没有存档价值，只会污染模型配置。
        self._nan_grad_skips = getattr(self, '_nan_grad_skips', 0) + 1
        # 爆 NaN 常常是连续几十步，全打出来会把日志刷屏；同一轮里只提示前 3 次。
        if self._nan_grad_skips <= 3:
            io.log_info('[WARN] %s 的梯度出现 NaN/Inf，已丢弃本步更新（累计跳过 %d 次）。'
                        '偶发一次可忽略；连续出现请降低 lr，或开启 lr_warmup_steps / clipgrad。'
                        % (name, self._nan_grad_skips))
        return True

    def _train_one_step_split(self, warped_src, target_src, target_srcm, target_srcm_em,
                              warped_dst, target_dst, target_dstm, target_dstm_em,
                              in_srcm=None, in_dstm=None):
        """DFL_SPLIT_BRANCH=1 的独立训练步：两条支路各自 前向→loss→backward。

        与 train_one_step 的老路径数学等价，只是把「两条支路同时活着的激活」
        改成「先 A 后 B，A 在 backward 后释放」。峰值从 A+B 降到 max(A,B)。

        梯度在两次 scale_backward 里自然累加（scale_backward 只做 loss*scale +
        backward，unscale 在 _prec.step 里做一次），所以这一步只 step 一次。
        """
        _acc = max(1, int(self.options.get('accum_steps',
                                   getattr(self, 'accum_steps', 1)) or 1))
        _ai = int(getattr(self, '_accum_i', 0))
        _do_step = (_ai + 1) >= _acc
        _first = _ai == 0

        if _first:
            self.src_dst_opt.zero_grad()

        _ac = torch.cuda.amp.autocast(dtype=self._prec.autocast_dtype,
                                      enabled=self._prec.autocast_dtype is not None)
        _parts = {}

        # ---- 趟 1：src ----
        with _ac:
            _fw_s = self._forward_df_src_only(warped_src, target_src, in_srcm=in_srcm)
        _fw_s = {k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point()
                     and v.dtype != torch.float32 else v) for k, v in _fw_s.items()}
        # 返回顺序是 (src_loss, dst_loss, extra_style, extra_masked_gan, parts)。
        # dst_loss 在 skip_dst=True 时是 zeros_like(src_loss) —— 那是**向量**，
        # 绝不能加进标量和里，否则 backward 报 "grad can be implicitly created
        # only for scalar outputs"。所以这里用 _dv_junk 明确丢掉。
        _sv, _dv_junk, _z2, _z3, _ps = self._recon_losses(
            target_src, target_dst, target_srcm, target_dstm,
            target_srcm_em, target_dstm_em, _fw_s, skip_dst=True)
        _g1 = _sv.mean() + _z2 + _z3
        if _acc > 1:
            _g1 = _g1 / _acc
        self._prec.name = 'G'
        _ok1 = self._prec.scale_backward(_g1)
        del _fw_s, _g1
        if _ps:
            _parts.update(_ps)

        # ---- 趟 2：dst ----（src 的激活到这里已经释放）
        with _ac:
            _fw_d = self._forward_dst_only(warped_dst, target_dst, in_dstm=in_dstm)
        _fw_d = {k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point()
                     and v.dtype != torch.float32 else v) for k, v in _fw_d.items()}
        _dv, _z4, _z5, _pd = self._dst_only_losses(target_dst, target_dstm, _fw_d)
        _g2 = _dv.mean() + _z4 + _z5   # _z4/_z5 是 _dst_only_losses 返回的两个 0.0 标量
        if _acc > 1:
            _g2 = _g2 / _acc
        _ok2 = self._prec.scale_backward(_g2)
        del _fw_d, _g2
        if _pd:
            _parts.update({('dst_' + k): v for k, v in _pd.items()})

        # ---- 更新 ----
        if float(getattr(self.src_dst_opt, '_lr_factor', 1.0)) < 1.0:
            try:
                self.src_dst_opt.observe_loss(
                    float(_sv.mean().detach().cpu()) + float(_dv.mean().detach().cpu()))
            except Exception:                                      # noqa: BLE001
                pass
        if _do_step and bool(_ok1) and bool(_ok2):
            _ok = self._prec.step(self.src_dst_opt, params=self._src_dst_params())
            self._prec.update()
            if not _ok:
                self._maybe_degrade()
        self._accum_i = 0 if _do_step else (_ai + 1)

        # 返回格式必须和主路径一致：(float, float, gan, parts)。
        # onTrainOneIter 里是 float(loss[1]) 直接取标量，传向量会报
        # "only one element tensors can be converted to Python scalars"。
        self._last_src_loss_per_sample = _sv.detach().cpu()
        self._last_dst_loss_per_sample = _dv.detach().cpu()
        _means = torch.stack([_sv.mean(), _dv.mean()]).detach().cpu()
        return (float(_means[0]), float(_means[1]), 0.0, _parts)

    def train_one_step(self, warped_src, target_src, target_srcm, target_srcm_em, warped_dst, target_dst, target_dstm, target_dstm_em, in_srcm=None, in_dstm=None):
        # ===== XLA eager mode dispatch =====
        if self.options.get('eager_mode', False):
            return self._xla_train_one_step(
                warped_src, target_src, target_srcm, target_srcm_em,
                warped_dst, target_dst, target_dstm, target_dstm_em,
            )

        # ---- torch.profiler（DFL_TORCH_PROF=起始步:步数）----
        if _TPROF_N:
            _TI = _TPROF['iter'] = _TPROF['iter'] + 1
            if _TI == _TPROF_FROM:
                import torch.profiler as _tprof
                _TPROF['prof'] = _tprof.profile(
                    activities=[_tprof.ProfilerActivity.CPU, _tprof.ProfilerActivity.CUDA],
                    record_shapes=False,
                    profile_memory=False,
                    with_stack=False,
                )
                _TPROF['prof'].__enter__()
            elif _TI == _TPROF_FROM + _TPROF_N and _TPROF['prof'] is not None:
                _pr = _TPROF['prof']
                _TPROF['prof'] = None
                try:
                    _pr.__exit__(None, None, None)
                    _ka = _pr.key_averages()
                    io.log_info('[TPROF] 最耗时的算子（%d 步合计）:' % _TPROF_N)
                    # torch 2.7 的 EventList 用 self_device_time_total（微秒）；
                    # 老版本可能是 self_cuda_time_total，逐个试。
                    def _dt_of(r):
                        for _n in ('self_device_time_total', 'self_cuda_time_total',
                                   'device_time_total', 'cuda_time_total'):
                            _v = getattr(r, _n, None)
                            if _v:
                                return float(_v)
                        return 0.0
                    _rows = sorted(_ka, key=_dt_of, reverse=True)
                    _shown = 0
                    for _r in _rows:
                        _dt = _dt_of(_r)
                        if _dt <= 0 or _shown >= 40:
                            continue
                        io.log_info('    %9.2f ms  %-56s x%d'
                                    % (_dt / 1000.0, str(_r.key)[:56], _r.count))
                        _shown += 1
                    if _shown == 0:
                        # 兜底：整个表打出来（前 60 行），至少能看到 CPU 侧热点
                        io.log_info(_pr.key_averages().table(
                            sort_by='cpu_time_total', row_limit=60))
                except Exception as _e:
                    io.log_info('[TPROF] dump 失败: %s' % _e)

        # ---- GPU 段细分计时（DFL_PROFILE=1）----
        _tp = _PROF_ON
        if _tp:
            _tp0 = time.perf_counter()

        # to tensors (CUDA path)
        warped_src = self._np_to_torch(warped_src)
        warped_dst = self._np_to_torch(warped_dst)
        target_src = self._np_to_torch(target_src)
        target_dst = self._np_to_torch(target_dst)
        target_srcm = self._np_to_torch(target_srcm)
        target_srcm_em = self._np_to_torch(target_srcm_em)
        target_dstm = self._np_to_torch(target_dstm)
        target_dstm_em = self._np_to_torch(target_dstm_em)
        in_srcm = self._np_to_torch(in_srcm) if in_srcm is not None else None
        in_dstm = self._np_to_torch(in_dstm) if in_dstm is not None else None

        # blur-out-mask preprocessing
        if self.blur_out_mask:
            sigma = float(self.resolution) / 128.0

            srcm_anti = 1.0 - target_srcm
            x = nn.gaussian_blur(target_src * srcm_anti, sigma)
            y = 1.0 - nn.gaussian_blur(target_srcm, sigma)
            y = torch.where(y == 0, torch.ones_like(y), y)
            target_src = target_src * target_srcm + (x / y) * srcm_anti

            dstm_anti = 1.0 - target_dstm
            x = nn.gaussian_blur(target_dst * dstm_anti, sigma)
            y = 1.0 - nn.gaussian_blur(target_dstm, sigma)
            y = torch.where(y == 0, torch.ones_like(y), y)
            target_dst = target_dst * target_dstm + (x / y) * dstm_anti

        # 冻结 decoder_dst（DF 架构）：训练只跑 src 分支，前向+反向完全跳过 dst（真正提速）
        _freeze_ddst = ('df' in self.archi_type) and bool(self.options.get('freeze_decoder_dst', False))
        # 预训练单支路 与 冻结dst 共用同一条 src-only 前向
        _src_only = _freeze_ddst or getattr(self, 'pretrain_single_decoder', False)

        # 换脸输出 pred_src_dst / pred_src_dst_no_code_grad 只服务 face_style / bg_style。
        # 两者都为 0（默认）时无人读取 -> 跳过它们的 forward，省掉两次 decoder 前向。
        _face_style_on = (not self.pretrain) and float(self.options['face_style_power']) != 0.0
        _bg_style_on = (not self.pretrain) and float(self.options['bg_style_power']) != 0.0
        _need_swap = (not _src_only) and (_face_style_on or _bg_style_on or (self._id_power() > 0.0 and _ID_LOSS_SWAP))
        _need_swap_ng = (not _src_only) and _face_style_on

        # ================= 两支路拆开 backward（DFL_SPLIT_BRANCH=1）=================
        #
        # 原来一次前向把 src 和 dst 都算完，再统一 backward —— 两条支路的激活只能
        # 同时活着，峰值 = A 全部 + B 全部。这里改成完全独立的两次：
        #
        #     前向A → lossA → backwardA   （A 的激活到这里就放掉）
        #     前向B → lossB → backwardB
        #     step                        （梯度在两次 backward 里累加，只 step 一次）
        #
        # 峰值因此从「A+B」降到「max(A,B)」。算的东西一模一样，时间≈0，纯显存收益。
        # df-udt416 bs2 约 -0.5 GB、bs4 约 -1.0 GB。
        #
        # 前置条件：所有「需要两条支路同时在场」的 loss 项都必须为 0。
        # 任一条不满足就走老路径（下面那段完全没动）。
        _split_ok = (
            _SPLIT_BRANCH and not _src_only
            and not _need_swap and not _need_swap_ng
            and float(self.options['face_style_power']) == 0.0
            and float(self.options['bg_style_power']) == 0.0
            and float(self.options['true_face_power']) == 0.0
            and float(self.options.get('gan_power', 0.0)) == 0.0
            and float(getattr(self, 'vgg_perceptual_power', 0.0) or 0.0) == 0.0
            and float(getattr(self, 'edge_enhance_power', 0.0) or 0.0) == 0.0
            and not self.eyes_mouth_prio
            and self._id_power() == 0.0
            and getattr(self, 'random_color_alg', 'none') not in ('rct', 'mt', 'lct')
            and not self.options.get('gradient_checkpointing', False)
        )
        if _split_ok:
            return self._train_one_step_split(
                warped_src, target_src, target_srcm, target_srcm_em,
                warped_dst, target_dst, target_dstm, target_dstm_em,
                in_srcm=in_srcm, in_dstm=in_dstm)

        with torch.cuda.amp.autocast(dtype=self._prec.autocast_dtype,
                            enabled=self._prec.autocast_dtype is not None):
            if _src_only:
                fw = self._forward_df_src_only(warped_src, target_src, in_srcm=in_srcm)
            else:
                if 'df' in self.archi_type:
                    fw_fn = self._forward_df
                else:
                    fw_fn = self._forward_liae

                if self.options.get('gradient_checkpointing', False) and self.is_training:
                    fw = torch.utils.checkpoint.checkpoint(
                        fw_fn, warped_src, warped_dst,
                        need_swap=_need_swap, need_swap_ng=_need_swap_ng,
                        target_src=target_src, target_dst=target_dst,
                        in_srcm=in_srcm, in_dstm=in_dstm,
                        use_reentrant=False)
                else:
                    fw = fw_fn(warped_src, warped_dst, _need_swap, _need_swap_ng,
                               target_src, target_dst, in_srcm=in_srcm, in_dstm=in_dstm)

        # ★ 损失计算一律在 fp32 下做。
        #
        #   原来只有 bf16 才转 float32，fp16 时 fw 保持 half 直接进 _recon_losses。
        #   而 loss 里有平方、除法、DSSIM 的结构相似度、遮罩归一化 —— 这些在 fp16
        #   的 3 位十进制精度下很容易失真成 nan/inf。
        #   实测 DF-UDT416 开 fp16 时前 20 步全是 `loss 非有限`，第 21 步触发降级
        #   到 bf16 才恢复；而 bf16 之所以没这问题，恰恰是因为它在这行被转成了 fp32。
        #
        #   转 fp32 的代价只在 loss 那几十个张量上（几 MB），相对整个 forward 可忽略。
        #   梯度仍然回传到 fp16 的 pred 上，autocast 的反向不受影响。
        fw = {k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() and v.dtype != torch.float32
                  else v) for k, v in fw.items()}

        # 诊断开关：DFL_DEBUG_NAN=1 时逐项报告 forward 输出里的非有限值。
        # 默认关闭，零开销。
        if os.environ.get("DFL_DEBUG_NAN"):
            _bad = []
            for _k, _v in fw.items():
                if isinstance(_v, torch.Tensor) and _v.is_floating_point():
                    if not torch.isfinite(_v).all():
                        _fin = torch.isfinite(_v)
                        _bad.append("%s nan=%d max=%.3g" % (
                            _k, int((~_fin).sum()),
                            float(_v[_fin].abs().max()) if _fin.any() else float("inf")))
            if _bad:
                io.log_info("[NAN] iter %d: %s" % (self.get_iter(), " | ".join(_bad[:6])))

        # 输出饱和检测：pred 一旦退化成常数（整块全白/全黑），梯度就没了，继续训也回不来。
        # 只报警、不动权重（安全）；每 200 迭代看一次，代价是一次 std()。
        if self.is_training and (self.get_iter() % 200 == 0):
            try:
                _sd = float(fw['pred_src_src'].detach().float().std())
                if _sd < 1e-4:
                    io.log_info('[警告] pred 输出已饱和 (std=%.2e，恒为常数)：模型已退化，'
                                '建议回滚备份或重开模型' % _sd)
            except Exception:
                pass

        # Inter code 分布日志
        _log_interval = int(self.options.get('log_code_stats', 0))
        if _log_interval > 0 and self.get_iter() % _log_interval == 0:
            _frozen = self.options.get('freeze_inter', False) or self.options.get('freeze_inter_AB', False)
            if not _frozen and 'src_code' in fw and 'dst_code' in fw:
                sc = fw['src_code'].float()
                dc = fw['dst_code'].float()
                mu_s, mu_d = sc.mean(0), dc.mean(0)
                var_s, var_d = sc.var(0), dc.var(0)
                io.log_info(f'[CODE] iter={self.get_iter():07d}  mu_gap={(mu_s-mu_d).abs().mean().item():.6f}  var_gap={(var_s-var_d).abs().mean().item():.6f}  mu_s={mu_s.mean().item():.4f}  var_s={var_s.mean().item():.4f}')

        src_loss_vec, dst_loss_vec, extra_style_loss, extra_masked_gan_loss, _loss_parts = self._recon_losses(
            target_src, target_dst, target_srcm, target_dstm, target_srcm_em, target_dstm_em, fw,
            skip_dst=_src_only,
        )
        if _tp:
            _tp1 = time.perf_counter()

        G_loss = src_loss_vec.mean() + dst_loss_vec.mean() + extra_style_loss + extra_masked_gan_loss

        # true_face (DF only)
        true_face_power = float(self.options['true_face_power'])
        D_code_loss = None
        if true_face_power != 0.0 and not self.pretrain and 'df' in self.archi_type and not _freeze_ddst:
            src_code_d = self.code_discriminator(fw['src_code'])
            dst_code_d = self.code_discriminator(fw['dst_code'])

            ones_src = torch.ones_like(src_code_d)
            zeros_src = torch.zeros_like(src_code_d)
            ones_dst = torch.ones_like(dst_code_d)

            G_loss = G_loss + true_face_power * F.binary_cross_entropy_with_logits(src_code_d, ones_src)

            D_code_loss = 0.5 * (
                F.binary_cross_entropy_with_logits(dst_code_d, ones_dst)
                + F.binary_cross_entropy_with_logits(src_code_d.detach(), zeros_src)
            )

        # GAN
        D_gan_loss = None
        # 判别器 loss 单独记一份进 loss_history：它是判断 GAN 有没有失衡的唯一信号
        # （0.693 = 判别器在瞎猜；→0 判别器赢麻了，生成器学不到东西；→1.4 反过来）。
        # GAN 关闭时恒为 0.0 —— 每行长度必须一致，否则 get_loss_history_preview
        # 的 np.array 会退化成 object 数组直接报错。
        gan_loss_val = 0.0
        if self.gan_power != 0.0:
            pred_src_src = fw['pred_src_src']
            target_src_masked_opt = target_src * target_srcm if self.masked_training else target_src
            pred_src_src_masked_opt = pred_src_src * target_srcm if self.masked_training else pred_src_src

            # ★ 判别器也走 autocast。
            #
            # 原来 D 的三次前向全在 2731 那个 autocast 之外，跑的是完整 fp32 ——
            # 等于放弃 tensor core。416/bs2 实测单次 fwd+bwd：fp32 30.6ms → bf16 16.4ms，
            # 每步 3 前向 + 3 反向，92ms → 49ms（占整步 20% → 11%）。
            #
            # BCEWithLogits 在 autocast 的 fp32 白名单里，会自动升 fp32 求值、梯度也按
            # fp32 累进 .grad，所以判别器自身的数值安全不受影响；喂进去的特征图落到
            # bf16（8 位尾数）—— 那些图本来就来自 bf16 的 AE 前向。
            _amp = torch.cuda.amp.autocast(dtype=self._prec.autocast_dtype,
                                           enabled=self._prec.autocast_dtype is not None)
            with _amp:
                pred_d1, pred_d2 = self.D_src(pred_src_src_masked_opt)
                tgt_d1, tgt_d2 = self.D_src(target_src_masked_opt)
            # ★ 绝不在这里 clamp。曾经写过 `pred_d1 = torch.clamp(pred_d1, ±20)`，
            # 理由是「BCE 在 |logit|>20 时梯度饱和到 1e-9」。**那是把 loss 值当成了梯度。**
            #
            #   BCEWithLogits 对 logit 的梯度 = sigmoid(z) - y
            #   z = +4756, y = 0  →  梯度 = 1.000000（满额）
            #
            # 而 clamp 对越界输入 backward 传的是 0。于是只要 |z| > 20，
            # D_gan_loss.backward() 给 D_src 全部参数送去的梯度恰好为 0，opt.step() 空转 ——
            # 判别器一步都没动过，永久停在那个巨大值上，而且**自我锁定**：
            # 进不了 20 以内就永远出不来。实测现象就是 d_gan 恒为 4756 而 g_gan 恒为 0。
            #
            # PyTorch 的 BCEWithLogits 是 softplus 形式，z=4756 不会 inf/nan，梯度天然
            # 有界（≤1），配合 clipnorm 完全够用。所以两侧都用原始 logits；
            # 唯一需要限幅的是喂进 G_loss 的那个**标量**（见下面 torch.clamp(G_gan_loss)）。
            pred_d1_raw, pred_d2_raw = pred_d1, pred_d2
            tgt_d1_raw, tgt_d2_raw = tgt_d1, tgt_d2

            ones1 = torch.ones_like(tgt_d1)
            zeros1 = torch.zeros_like(pred_d1)
            ones2 = torch.ones_like(tgt_d2)
            zeros2 = torch.zeros_like(pred_d2)

            # 记录值也直接用原始 logit —— 已经没有任何地方还读钳制后的版本了。


            # ★★ D 侧必须用**独立的一次前向**，输入 detach。两个理由：
            #
            # 1) 这里曾经写 BCE(pred_d1_raw.detach(), zeros) —— 但 detach 切断的不只是
            #    「假样本 -> G」的梯度，**把「假样本 -> D 参数」也切断了**。于是 D 的目标只剩
            #    单侧的 BCE(z_real, 1)，梯度 = sigmoid(z) - 1 <= 0：**只会抬高 logit，
            #    没有任何一项把它压下来**。更糟的是 z > 17 时 sigmoid(z) 在 fp32 里精确
            #    等于 1.0 -> 梯度恰好 0 -> 自我锁定，永远回不来。
            #
            #    实测（真实 GAN.pth）：当前写法 ||D.grad|| = 0.0（精确 0）；换成不 detach
            #    的 上游 写法立刻 29977。fresh init 模拟 400 步，logit 从 0.18 涨到 1945。
            #
            # 2) 不能简单把 detach 删掉：G 的 backward 在前面，会先释放 D_src(pred) 那张图，
            #    D 的 backward 在后 -> Trying to backward through the graph a second time。
            #    而且 pred_*_raw 在 G_loss 里没 detach，G 的 backward 会往 D 的参数里写一份
            #    方向相反的梯度（「让假样本更像真」），污染 D 的更新。
            #
            # 所以：**D 单独跑一次前向，输入 detach**。图与 G 完全隔离，两条 backward 互不
            # 干扰，也不会二次反向。代价是多一次 D 前向（18M 参数，相对重建可忽略）。
            _d_in = pred_src_src_masked_opt.detach()
            with _amp:
                d1f, d2f = self.D_src(_d_in)
            # 两路都保留梯度：D 必须同时学「真图→1」和「假图→0」。
            #
            # 曾经试过复刻 4.0 的写法（`BCE(d1f.detach(), 0)`，切断假样本那一路），
            # 实测 250 步内 D 就把 real/fake 一起推到 +126、D_gan 冲到 262 —— 因为梯度
            # 只剩 `sigmoid(z_t) − 1`，D 只会把所有输入都判成「真」，是单向膨胀不是学习。
            #
            # 两路都有梯度时 D 的梯度是 `(sigmoid(z_t) − 1) + (sigmoid(z_p) − 0)`，
            # 在 z_t ≈ z_p 处精确抵消 —— 那个鞍点的成因是 D 对输入几乎不敏感
            # （实测 dinmax=0.30 的输入差异只换来 |z|max=0.0009 的输出差异，增益 0.003），
            # 根子在 8 层 LeakyReLU(0.2) 的增益衰减。早期曾给所有 conv 加 use_wscale
            # 来保方差，实测**无效**（Adam 的有效步长≈lr×wscale，各层差 28 倍 → 顶层
            # 飞快、底层不动）—— 已撤掉，回到官方原版的 xavier 初始化（见 docs/56）。
            #
            # 注意：`d1f` 来自**独立前向**（输入 detach 过），不是复用 G 的图 ——
            # 直接复用 pred_d1_raw 会在 G 的 backward 之后二次反向。
            D_gan_loss = 0.5 * (
                F.binary_cross_entropy_with_logits(tgt_d1_raw, torch.ones_like(tgt_d1_raw))
                + F.binary_cross_entropy_with_logits(d1f, torch.zeros_like(d1f))
            ) + 0.5 * (
                F.binary_cross_entropy_with_logits(tgt_d2_raw, torch.ones_like(tgt_d2_raw))
                + F.binary_cross_entropy_with_logits(d2f, torch.zeros_like(d2f))
            )
            # 记录用同一个数，不再重算一遍（原来那两个 try 块是纯冗余）
            D_gan_measured = D_gan_loss.detach()

            # 生成器这一侧的 GAN loss 单独留一份。
            #
            # 判别器和生成器是**对着干**的两个数：D 想压到 0，G 想把它抬起来。
            # 只看一个数判断不了谁占上风 —— 必须两条一起看（GAN 训练的老规矩）。
            # 之前只记了 D 那一条，界面上自然只有一条线。
            # G 侧同样用原始 logits。z 很大时梯度本来就趋近 0（sigmoid(z)-1），
            # 钳 logit 没有帮助；真正要防的是「D 塌陷时 G 被一个巨大 loss 拖着走」，
            # 所以只对**标量**设上限，不碰 logit。
            # ★ GAN 健康度诊断：loss 分不出「真平衡」和「判别器死了」。
            #
            # d_gan ≈ 1.386 (2·ln2) 有两种成因：
            #   (a) 判别器真的分辨不出真假  → GAN 在纳什平衡，健康
            #   (b) 判别器输出恒为 0（死了）→ 同样得到 1.386，但是坏的
            # 唯一能把两者分开的数就是 real 与 fake 的 logit 差：
            #   gap 稳定在 0.5~2 且会周期性拉开 → 健康
            #   gap 恒等于 0.00x               → 判别器输出与输入无关
            # 每 50 步打一行，跟着 _train_last.log 一起落盘，界面「输出」页也能看到。
            if self.get_iter() % 50 == 0:
                try:
                    _zt = float(tgt_d1_raw.mean().detach().cpu())
                    _zp = float(pred_d1_raw.mean().detach().cpu())
                    # ★ 关键：D 的两个**输入**差多少。
                    #
                    # gap 恒为 0.0000 时只有两种可能：D 对任何输入都输出常数（死了），
                    # 或者真假输入本来就几乎一样（梯度正负抵消）。这个数能分开它们：
                    #   输入差 ≈ 0         → 同一张图 / mask 把差异抹平了
                    #   输入差 0.0x~0.1x   → D 该能分辨，分辨不出说明 D 自身有问题
                    _dd = (pred_src_src_masked_opt - target_src_masked_opt).abs()
                    _din = float(_dd.mean().detach().cpu())
                    _din_max = float(_dd.max().detach().cpu())
                    try:
                        _wn = float(torch.sqrt(sum(
                            p.detach().pow(2).sum() for p in self.D_src.get_weights())))
                    except Exception:                  # noqa: BLE001
                        _wn = -1.0
                    # ★ 关键：逐像素的 logit 差。
                    #
                    # 上面那个 gap（两个 mean 相减）会严重低估判别器的分辨力：
                    # 实测输入 dinmax=0.22 时，输出 |z|max 有 0.535，但两个 mean 只差
                    # 0.0009 —— 因为差异分散在正负两侧，求均值正好抵掉。
                    # 梯度来自每一个像素，不是来自均值，所以这里必须看 |z_t - z_p| 的均值。
                    _dpix = float((tgt_d1_raw - pred_d1_raw).abs().mean().detach().cpu())
                    _dpix_max = float((tgt_d1_raw - pred_d1_raw).abs().max().detach().cpu())
                    # kernel std 是最直接的指标：去掉 use_wscale 后健康权重各层 3x3 std
                    # 随 fan_in 变化（~0.03~0.08）；被「重置兜底」洗成 N(0,0.02) 则是全
                    # 0.0200（各层几乎相同，比值≈1）—— 一眼就能看出来。
                    # 而 |w| 对「同向小步」是盲的：实测 150 步里逐元素 |dW|rms 已到 8.9e-5，
                    # 但 L2 范数只动了 0.0009（位移与权重向量近似正交）。
                    _sd = -1.0
                    try:
                        _c0 = getattr(self.D_src, 'convs', None)
                        if _c0:
                            _sd = float(_c0[0].weight.detach().float().std())
                    except Exception:                  # noqa: BLE001
                        _sd = -1.0
                    # dz 用 %.3e：%.5f 只分辨到 5e-6，1e-11 和 0 打印出来一样，会掩盖
                    # 「正在变坏」还是「完全死透」。另外给出增益比 dz/dinmax。
                    _gain = (_dpix / _din_max) if _din_max > 1e-9 else 0.0
                    _msg = ('[GAN] it=%d real=%+.4f fake=%+.4f gap=%+.4f |z|max=%.3g'
                            ' dz=%.3e dzmax=%.2e din=%.5f dinmax=%.4f gain=%.2e'
                            ' std=%.4f |w|=%.1f')
                    io.log_info(_msg % (
                        self.get_iter(), _zt, _zp, _zt - _zp,
                        float(tgt_d1_raw.abs().max().detach().cpu()),
                        _dpix, _dpix_max, _din, _din_max, _gain, _sd, _wn))
                except Exception:                      # noqa: BLE001
                    pass
            G_gan_loss = (
                F.binary_cross_entropy_with_logits(pred_d1_raw, torch.ones_like(pred_d1_raw))
                + F.binary_cross_entropy_with_logits(pred_d2_raw, torch.ones_like(pred_d2_raw))
            )
            # clamp 上限 20→4：D 变强时 GAN 项最多 0.1×4=0.4，别压过重建项（0.25）
            # 把 detail 残差推爆（lr 提 3 倍那次就是这么雪崩的）
            G_loss = G_loss + self.gan_power * torch.clamp(G_gan_loss, max=4.0)
            gan_loss_val = float(D_gan_measured.detach().cpu())
            # 注意：这里是 _loss_parts（_recon_losses 返回的），不是 _recon_losses
            # 内部的 _parts —— 那个是局部变量，这里取不到。
            try:
                _loss_parts["d_gan"] = float(D_gan_measured.detach().cpu())
                _loss_parts["g_gan"] = float(G_gan_loss.detach().cpu())
            except Exception:                          # noqa: BLE001
                pass

        # ---- 梯度累积：等效批次 = batch_size x accum_steps ----
        # 移植自我们自己的 4.0（DeepFaceLab-PyTorch/models/Model_SAEHD/Model_pytorch.py:2064）。
        # 每个 micro-batch 的 loss 除以 accum，梯度求和后才等价于一个大 batch；
        # 只有窗口最后一步才 step()，其余只 backward 累积。
        # 每步都读 options：训练中热改能立刻生效。
        _acc = max(1, int(self.options.get('accum_steps',
                                       getattr(self, 'accum_steps', 1)) or 1))
        _ai = int(getattr(self, '_accum_i', 0))
        _do_step = (_ai + 1) >= _acc
        _first = _ai == 0

        # backward + optimizer steps
        # 平台期检测：把监测指标喂给优化器。用 src+dst 的和（与界面显示的两个 loss 同源），
        # 必须放在 step() 之前 —— step() 里判断"是否刚好积累够一个窗口"依赖这里已经入列。
        # 拿不到 float 时（XLA 等）静默跳过，不影响训练。
        #
        # ★ 只在平台期检测真的开启时才取 loss。
        #
        # Adam/AdaBelief 的 observe_loss 第一行就是 `if self._lr_factor >= 1.0: return`，
        # 而 lr_plateau_factor 默认 1.0 —— **默认配置下这两个 .cpu() 的结果 100% 被丢掉**。
        #
        # 代价不只是 2 次 D2H：.cpu() 会阻塞到 forward+loss 全部算完，而它位于
        # backward 之前 —— GPU 在「CPU 重新灌 backward kernel」的整段时间里空转。
        # DF-UDT416 的 backward 约 400~600 个 kernel，按 5 µs/launch ≈ 2~3 ms/步。
        if float(getattr(self.src_dst_opt, '_lr_factor', 1.0)) < 1.0:
            try:
                self.src_dst_opt.observe_loss(
                    float(src_loss_vec.mean().detach().cpu()) + float(dst_loss_vec.mean().detach().cpu()))
            except Exception:
                pass
        if _acc > 1:
            G_loss = G_loss / _acc
        if _first:
            self.src_dst_opt.zero_grad()
        # ★ 精度状态机接管：先查 loss 是否有限，fp16 走缩放，
        #   然后 unscale + 梯度检查 + step。见 core/precision.py。
        #   注意：scale_backward 每步都要调（梯度要累积），step 只在窗口末尾调。
        self._prec.name = 'G'
        # 第三层保护：每 100 步抽检权重本身。梯度层查不出「step 完权重变 inf」
        # 那种情况（Adam 的 v 累加器爆掉就是这样），只能看参数。
        #
        # ★ 权重坏了必须停，不能只打日志。以前这里只 log_info，于是权重变 nan 之后
        #   训练还能继续跑几万步 —— 每步前向输出 nan、loss 记成 nan，梯度检查在
        #   _prec.step 里被拦住（权重不会再变），但 GPU 一直在空转。
        #   实测 DF-UDT416 就这样空转了 16000 步。
        #   连续 2 次（= 200 步）确认才抛，避免单次偶发误判打断训练。
        if (self.get_iter() % 100) == 0:
            if not precision.weights_all_finite(self):
                self._bad_weight_hits = int(getattr(self, '_bad_weight_hits', 0)) + 1
                io.log_info('[精度] 权重已出现非有限值（iter %d，连续 %d 次）。'
                            % (self.get_iter(), self._bad_weight_hits))
                if self._bad_weight_hits >= 2:
                    raise RuntimeError(
                        '权重已损坏（iter %d 连续 %d 次检出非有限值）。训练停止，'
                        '请从最近的备份恢复。' % (self.get_iter(), self._bad_weight_hits))
            else:
                self._bad_weight_hits = 0
        # ★★ 关键：G 的 backward 期间必须关掉判别器参数的 requires_grad。
        #
        # 为什么：G_loss 里有 `gan_power * BCE(D_src(pred), 1)` 这一项 —— 它要求判别器
        # **把假图判成真**，梯度会一路回传到 D_src 的 36 个张量上。
        #
        # 而 D 自己的 loss 要的是反方向（认出假图）。两股力正负抵消。
        #
        # 更糟的是梯度累积下这个污染会被**攒进 D 的更新**：清零只发生在 `_first`
        # （窗口第一步），而 `_acc=2` 时：
        #
        #   步1 (_first=True)  : G.backward() 写污染 → D.zero_grad() 清掉 ✓ → D_gan 累积 grad1
        #   步2 (_first=False) : G.backward() 又写污染 → **不清零** ✗ → D_gan 累积 grad2
        #                        → D.step() 用 (grad1 + 污染 + grad2) 更新
        #
        # 于是 D 每两轮就被自己的敌人推一把，学习信号被抵消 —— 实测现象就是
        # `gap` 恒为 0.0000、1100 步一步不动，`|z|max` 从 0.017 慢慢滑向 0.013（往中性收敛）。
        #
        # 关掉 requires_grad 之后，G 只更新它自己的参数，D 的 grad 里只剩 D_gan_loss。
        # 代价是每步多遍历 36 个张量，几十微秒。
        _d_params_for_g = []
        try:
            _d_params_for_g = list(self.D_src.get_weights())
            for _p in _d_params_for_g:
                _p.requires_grad_(False)
        except Exception:                                   # noqa: BLE001
            _d_params_for_g = []
        try:
            _g_backward_ok = self._prec.scale_backward(G_loss)
        finally:
            for _p in _d_params_for_g:
                try:
                    _p.requires_grad_(True)
                except Exception:                           # noqa: BLE001
                    pass
        if _g_backward_ok:
            if _do_step:
                _g_ok = self._prec.step(self.src_dst_opt, params=self._src_dst_params())
                self._prec.update()
                if not _g_ok:
                    self._maybe_degrade()
        else:
            # loss 本身非有限（fp16 前向溢出最常见：权重或激活超 65504）。
            # 以前这里什么都不做 —— 于是 fp16 溢出后 loss 一直 nan、权重一直不变，
            # 既不 step 也不降级，训练无限空转。实测 DF-UDT416 空转 16000 步。
            self._maybe_degrade()

        # Update discriminators
        if D_code_loss is not None:
            if _acc > 1:
                D_code_loss = D_code_loss / _acc
            if _first:
                self.D_code_opt.zero_grad()
            self._prec.name = 'D_code'
            if self._prec.scale_backward(D_code_loss):
                if _do_step:
                    if not self._prec.step(self.D_code_opt, params=self._d_code_params()):
                        self._maybe_degrade()
                    self._prec.update()

        if D_gan_loss is not None:
            if _acc > 1:
                D_gan_loss = D_gan_loss / _acc
            if _first:
                self.D_src_dst_opt.zero_grad()
            self._prec.name = 'D_gan'
            if self._prec.scale_backward(D_gan_loss):
                if _do_step:
                    # ★ 直接测：判别器到底有没有梯度、step 有没有真的改权重。
                    #
                    # 之前一直在争论「梯度是不是抵消了」，但没有任何一行实测数据。
                    # 这里在 step 前后各抓一次，把结论钉死：
                    #   |g|      = 0        -> 梯度真的没传过来（图断了）
                    #   |g|      > 0 且 dW>0 -> 更新生效，是学习太慢
                    #   |g|      > 0 且 dW=0 -> 优化器没动（lr=0 / step 被跳过）
                    _dbg = (self.get_iter() % 50 == 0)
                    _g_norm = -1.0
                    _g_cnt = 0
                    _w_before = None
                    if _dbg:
                        try:
                            _ws = list(self.D_src.get_weights())
                            _gs = [getattr(p, 'grad', None) for p in _ws]
                            _nv = [g for g in _gs if g is not None]
                            _g_cnt = len(_nv)
                            _g_norm = float(torch.sqrt(sum(g.detach().pow(2).sum() for g in _nv))) if _nv else -1.0
                            _w_before = [p.detach().clone() for p in _ws]
                        except Exception:                      # noqa: BLE001
                            _w_before = None
                    if not self._prec.step(self.D_src_dst_opt, params=self._d_src_dst_params()):
                        self._maybe_degrade()
                    self._prec.update()
                    if _dbg and _w_before is not None:
                        try:
                            _ws = list(self.D_src.get_weights())
                            _dw = 0.0
                            for _p, _b in zip(_ws, _w_before):
                                if _p.shape == _b.shape:
                                    _dw = max(_dw, float((_p.detach() - _b).abs().max()))
                            _lr_d = float(getattr(self.D_src_dst_opt, 'lr_cur',
                                                 getattr(self.D_src_dst_opt, 'lr', -1.0)) or -1.0)
                            io.log_info('[GAN-D] it=%d |g|=%.4e 有梯度=%d/%d maxdW=%.4e lr=%.2e'
                                        % (self.get_iter(), _g_norm, _g_cnt,
                                           len(_w_before), _dw, _lr_d))
                        except Exception:                      # noqa: BLE001
                            pass

        # ---- GPU 段耗时汇总（DFL_PROFILE=1）----
        if _tp:
            _tp2 = time.perf_counter()
            self._gp_n = getattr(self, '_gp_n', 0) + 1
            self._gp_fwd = getattr(self, '_gp_fwd', 0.0) + (_tp1 - _tp0)
            self._gp_bwd = getattr(self, '_gp_bwd', 0.0) + (_tp2 - _tp1)
            if self._gp_n >= 50:
                _n = self._gp_n
                io.log_info('[PROF-GPU] 近 %d 步: 前向+损失 %.0f ms | 反向+优化器 %.0f ms'
                            % (_n, self._gp_fwd / _n * 1000, self._gp_bwd / _n * 1000))
                self._gp_n = 0
                self._gp_fwd = 0.0
                self._gp_bwd = 0.0

        # 窗口计数：step 之后归零，否则继续累
        self._accum_i = 0 if _do_step else (_ai + 1)

        # per-sample 向量每步都要（难样本重采样要用它区分哪些图片 loss 高），
        # 和均值合并成同一次 GPU→CPU 同步：把两条 per-sample 向量 stack 后
        # 拷回 CPU，再在 CPU 上算均值 —— 同步次数和以前取均值一样（1 次）。
        # 预览用的 _last_* 也順带每步更新。
        _t_sync0 = time.perf_counter() if _PROF_ON else 0.0
        _ps_cpu = torch.stack([src_loss_vec.detach().float(),
                               dst_loss_vec.detach().float()]).cpu()
        self._last_src_loss_per_sample = _ps_cpu[0]
        self._last_dst_loss_per_sample = _ps_cpu[1]
        _means = _ps_cpu.mean(dim=1)
        if _PROF_ON:
            _sync_ms = (time.perf_counter() - _t_sync0) * 1000.0
            self._sync_n = getattr(self, '_sync_n', 0) + 1
            self._sync_acc = getattr(self, '_sync_acc', 0.0) + _sync_ms
            if self._sync_n >= 50:
                io.log_info('[PROF-SYNC] 近 %d 步: loss 同步 %.1f ms/步（等 GPU 算完，不可避免）'
                            % (self._sync_n, self._sync_acc / self._sync_n))
                self._sync_n = 0
                self._sync_acc = 0.0
        return (float(_means[0]),
                float(_means[1]),
                gan_loss_val,
                _loss_parts)

    # ---- XLA eager mode: compiled core ----
    def _xla_core(self, warped_src, target_src, target_srcm, target_srcm_em,
                  warped_dst, target_dst, target_dstm, target_dstm_em):
        """XLA 编译核心：forward + loss + backward + all optimizer steps 在一个函数内。"""
        # blur-out-mask preprocessing
        if self.blur_out_mask:
            sigma = float(self.resolution) / 128.0
            srcm_anti = 1.0 - target_srcm
            x = nn.gaussian_blur(target_src * srcm_anti, sigma)
            y = 1.0 - nn.gaussian_blur(target_srcm, sigma)
            y = torch.where(y == 0, torch.ones_like(y), y)
            target_src = target_src * target_srcm + (x / y) * srcm_anti
            dstm_anti = 1.0 - target_dstm
            x = nn.gaussian_blur(target_dst * dstm_anti, sigma)
            y = 1.0 - nn.gaussian_blur(target_dstm, sigma)
            y = torch.where(y == 0, torch.ones_like(y), y)
            target_dst = target_dst * target_dstm + (x / y) * dstm_anti

        # forward (XLA device, no autocast needed)
        # 冻结 decoder_dst（DF 架构）：训练只跑 src 分支
        _freeze_ddst = ('df' in self.archi_type) and bool(self.options.get('freeze_decoder_dst', False))
        _src_only = _freeze_ddst or getattr(self, 'pretrain_single_decoder', False)
        _face_style_on = (not self.pretrain) and float(self.options['face_style_power']) != 0.0
        _bg_style_on = (not self.pretrain) and float(self.options['bg_style_power']) != 0.0
        _need_swap = (not _src_only) and (_face_style_on or _bg_style_on or (self._id_power() > 0.0 and _ID_LOSS_SWAP))
        _need_swap_ng = (not _src_only) and _face_style_on
        if _src_only:
            fw = self._forward_df_src_only(warped_src, target_src)
        elif 'df' in self.archi_type:
            fw = self._forward_df(warped_src, warped_dst, _need_swap, _need_swap_ng, target_src, target_dst)
        else:
            fw = self._forward_liae(warped_src, warped_dst, _need_swap, _need_swap_ng, target_src, target_dst)

        # losses
        src_loss_vec, dst_loss_vec, extra_style_loss, extra_masked_gan_loss, _loss_parts = self._recon_losses(
            target_src, target_dst, target_srcm, target_dstm, target_srcm_em, target_dstm_em, fw,
            skip_dst=_src_only,
        )
        G_loss = src_loss_vec.mean() + dst_loss_vec.mean() + extra_style_loss + extra_masked_gan_loss

        # true_face (DF only)
        true_face_power = float(self.options['true_face_power'])
        D_code_loss = None
        if true_face_power != 0.0 and not self.pretrain and 'df' in self.archi_type and not _freeze_ddst:
            src_code_d = self.code_discriminator(fw['src_code'])
            dst_code_d = self.code_discriminator(fw['dst_code'])
            ones_src = torch.ones_like(src_code_d)
            zeros_src = torch.zeros_like(src_code_d)
            ones_dst = torch.ones_like(dst_code_d)
            G_loss = G_loss + true_face_power * F.binary_cross_entropy_with_logits(src_code_d, ones_src)
            D_code_loss = 0.5 * (
                F.binary_cross_entropy_with_logits(dst_code_d, ones_dst)
                + F.binary_cross_entropy_with_logits(src_code_d.detach(), zeros_src)
            )

        # GAN
        D_gan_loss = None
        if self.gan_power != 0.0:
            pred_src_src = fw['pred_src_src']
            target_src_masked_opt = target_src * target_srcm if self.masked_training else target_src
            pred_src_src_masked_opt = pred_src_src * target_srcm if self.masked_training else pred_src_src
            pred_d1, pred_d2 = self.D_src(pred_src_src_masked_opt)
            tgt_d1, tgt_d2 = self.D_src(target_src_masked_opt)
            # 同 2696 行：D 自己的训练步也要钳，否则权重继续被推爆，
            # 下一次前向又是 4688，钳制形同虚设。

            # 同 train_one_step：D 侧绝不 clamp（会把梯度清成 0，判别器学不动）



            ones1 = torch.ones_like(tgt_d1)
            zeros1 = torch.zeros_like(pred_d1)
            ones2 = torch.ones_like(tgt_d2)
            zeros2 = torch.zeros_like(pred_d2)
            D_gan_loss = 0.5 * (
                F.binary_cross_entropy_with_logits(tgt_d1, ones1)
                + F.binary_cross_entropy_with_logits(pred_d1.detach(), zeros1)
            ) + 0.5 * (
                F.binary_cross_entropy_with_logits(tgt_d2, ones2)
                + F.binary_cross_entropy_with_logits(pred_d2.detach(), zeros2)
            )
            G_loss = G_loss + self.gan_power * (
                F.binary_cross_entropy_with_logits(pred_d1, torch.ones_like(pred_d1))
                + F.binary_cross_entropy_with_logits(pred_d2, torch.ones_like(pred_d2))
            )

        # backward + optimizer steps (ALL inside compiled region)
        try:
            self.src_dst_opt.observe_loss(
                float(src_loss_vec.mean().detach().cpu()) + float(dst_loss_vec.mean().detach().cpu()))
        except Exception:
            pass
        self.src_dst_opt.zero_grad()
        G_loss.backward()
        self.src_dst_opt.step()

        if D_code_loss is not None:
            self.D_code_opt.zero_grad()
            D_code_loss.backward()
            self.D_code_opt.step()

        if D_gan_loss is not None:
            self.D_src_dst_opt.zero_grad()
            D_gan_loss.backward()
            self.D_src_dst_opt.step()

        return src_loss_vec, dst_loss_vec

    # ---- XLA eager mode: entry point ----
    def _xla_train_one_step(self, warped_src, target_src, target_srcm, target_srcm_em,
                            warped_dst, target_dst, target_dstm, target_dstm_em):
        """XLA 训练入口：numpy→XLA tensor，调用 torch_xla.compile 核心，返回 float loss."""
        device = self.device
        warped_src = torch.from_numpy(warped_src).float().to(device)
        warped_dst = torch.from_numpy(warped_dst).float().to(device)
        target_src = torch.from_numpy(target_src).float().to(device)
        target_dst = torch.from_numpy(target_dst).float().to(device)
        target_srcm = torch.from_numpy(target_srcm).float().to(device)
        target_srcm_em = torch.from_numpy(target_srcm_em).float().to(device)
        target_dstm = torch.from_numpy(target_dstm).float().to(device)
        target_dstm_em = torch.from_numpy(target_dstm_em).float().to(device)

        # Lazy-init compiled function (first call compiles, subsequent calls reuse)
        if not hasattr(self, '_xla_cached_step'):
            self._xla_cached_step = torch_xla.compile(self._xla_core)

        src_loss_vec, dst_loss_vec = self._xla_cached_step(
            warped_src, target_src, target_srcm, target_srcm_em,
            warped_dst, target_dst, target_dstm, target_dstm_em,
        )

        detach_device = torch.device('cpu')
        self._last_src_loss_per_sample = src_loss_vec.detach().to(detach_device)
        self._last_dst_loss_per_sample = dst_loss_vec.detach().to(detach_device)
        # XLA eager 路径不记 GAN（那边没有 D_src 前向），恒给 0.0 保持每行 3 项
        return (float(src_loss_vec.mean().detach().to(detach_device)),
                float(dst_loss_vec.mean().detach().to(detach_device)),
                0.0)

    # --- training hook ---
    def onTrainOneIter(self):
        if self.get_iter() == 0 and not self.pretrain and not getattr(self, 'pretrain_just_disabled', False):
            io.log_info('You are training the model from scratch. It is strongly recommended to use a pretrained model to speed up the training and improve the quality.\n')

        # 冻结 decoder_dst / 预训练单解码器时，dst 那一路根本不参与前向和反向 ——
        # 那就别取它。取一次要解码 + 增强 + deepcopy 一整个 batch（24 张 256×256
        # 的 float32 ≈ 18 MB/步），GPU 白白等这些没人读的数据。
        _freeze_ddst_now = ('df' in self.archi_type) and bool(
            self.options.get('freeze_decoder_dst', False))
        _src_only_now = _freeze_ddst_now or bool(
            getattr(self, 'pretrain_single_decoder', False))
        # ---- 分段计时（DFL_PROFILE=1 开）----
        # 只看最粗的两段：数据生成（CPU：解码 / warp / 颜色迁移 / deepcopy）
        # 和训练（GPU：前向 / 反向 / 优化器）。先知道大头在哪，再决定细分。
        # 默认关，不影响正常训练；time.perf_counter 本身 ~80ns，可忽略。
        _prof = _PROF_ON
        if _prof:
            _t0 = time.perf_counter()
        _samples = self.generate_next_samples(src_only=_src_only_now)
        if _prof:
            _t_data = time.perf_counter() - _t0
        _sb = _samples[0]
        # 没有 dst 那一路时用 src 占位：下游 _recon_losses 里有些 dst 张量是
        # 无条件算的（比如 target_dstm_blur），传 None 会直接炸。
        _db = _samples[1] if len(_samples) > 1 else _sb
        warped_src, target_src, target_srcm, target_srcm_em = _sb[:4]
        warped_dst, target_dst, target_dstm, target_dstm_em = _db[:4]
        _isi = getattr(self, '_src_inmask_idx', None)
        _idi = getattr(self, '_dst_inmask_idx', None)
        _in_srcm = _sb[_isi] if (_isi is not None and len(_sb) > _isi) else None
        _in_dstm = _db[_idi] if (_idi is not None and len(_db) > _idi) else None

        _ret = self.train_one_step(
            warped_src,
            target_src,
            target_srcm,
            target_srcm_em,
            warped_dst,
            target_dst,
            target_dstm,
            target_dstm_em,
            in_srcm=_in_srcm,
            in_dstm=_in_dstm,
        )

        if _prof:
            _t_step = time.perf_counter() - _t0 - _t_data
            self._prof_n = getattr(self, '_prof_n', 0) + 1
            self._prof_acc_data = getattr(self, '_prof_acc_data', 0.0) + _t_data
            self._prof_acc_step = getattr(self, '_prof_acc_step', 0.0) + _t_step
            if self._prof_n >= 50:
                n = self._prof_n
                d, s = self._prof_acc_data / n, self._prof_acc_step / n
                io.log_info('[PROF] 近 %d 步平均：数据 %.0f ms   训练 %.0f ms   合计 %.0f ms'
                            % (n, d * 1000, s * 1000, (d + s) * 1000))
                self._prof_n = 0
                self._prof_acc_data = 0.0
                self._prof_acc_step = 0.0

        src_loss, dst_loss, gan_loss = _ret[0], _ret[1], _ret[2]
        _parts = _ret[3] if len(_ret) >= 4 and isinstance(_ret[3], dict) else {}

        # 逐项返回：loss_history 的列数随之变长。顺序固定、新增项往后追加，
        # 不要插在中间 —— 否则老 dat 的列会错位。
        _out = [('src_loss', src_loss), ('dst_loss', dst_loss), ('gan_loss', gan_loss)]
        # ★ 这个白名单就是 loss_history 的列定义。加进 _loss_parts 但没列在这里的键
        # 会被**静默丢弃** —— 前端按列号取，拿不到就是 undefined -> 补 0。
        # 之前加 GAN 曲线时踩过：_loss_parts['d_gan'] 写进去了，这里没加，界面上
        # 永远是 0.00000。新增 loss 项时**两处都要改**。
        # ★ 合并成**一次** D2H 同步。
        #
        # 原来这里是「每个键各做一次 .mean().detach().cpu()」，默认配置下 _parts 里
        # 有 dssim / mse / mask / style / masked_gan 五项，后两项还是恒零的
        # torch.tensor(0.0) —— 也就是说每步白付 5 次 GPU→CPU 同步。
        #
        # 实测代价（DFL_TORCH_PROF，3 步）：aten::item → _local_scalar_dense
        # 42 次、每次 5.43 ms，合计占 38.19% 的 step 时间。也就是每次同步
        # 要把 GPU 队列整个抽干再补回来。5 次 → 1 次是直接的收益。
        _KEYS = ('dssim', 'mse', 'em', 'mask', 'edge', 'vgg', 'id', 'style',
                 'masked_gan', 'd_gan', 'g_gan',
                 'fixed_d_feat', 'fixed_d_feat_dst', 'fixed_d_logit')
        _scal = {}
        _tens = []
        _tkeys = []
        for _k in _KEYS:
            _v = _parts.get(_k)
            if _v is None:
                continue
            if torch.is_tensor(_v):
                if _v.numel() == 0:
                    _scal[_k] = 0.0
                    continue
                try:
                    _tens.append(_v.detach().mean().reshape(()).float())
                    _tkeys.append(_k)
                except Exception:                      # noqa: BLE001
                    _scal[_k] = 0.0
            else:
                try:
                    _scal[_k] = float(_v)
                except Exception:                      # noqa: BLE001
                    _scal[_k] = 0.0
        if _tens:
            try:
                _vals = torch.stack(_tens).cpu().tolist()   # ← 唯一一次同步
                _scal.update(zip(_tkeys, _vals))
            except Exception:                          # noqa: BLE001
                pass
        for _k in _KEYS:
            _out.append((_k, _scal.get(_k, 0.0)))
        # 把这一步的 per-sample loss 回传给数据加载器（难样本重采样）
        try:
            self._hard_feedback(src_only=_src_only_now)
        except Exception:
            pass
        return tuple(_out)

    def _hard_feedback(self, src_only=False):
        """把这一步每个样本的 loss 回传给对应 loader（高 loss → 后续多采几次）。"""
        if float(getattr(self, 'hard_sample_boost', 0.0) or 0.0) <= 0.0:
            return
        gens = getattr(self, 'generator_list', None) or []
        fns_all = getattr(self, 'last_filenames', None) or []
        for i, gen in enumerate(gens):
            if src_only and i > 0:
                break
            loader = getattr(gen, 'loader', None)
            if loader is None or not hasattr(loader, 'feedback_losses'):
                continue
            vec = self._last_src_loss_per_sample if i == 0 else self._last_dst_loss_per_sample
            names = fns_all[i] if i < len(fns_all) else None
            if vec is None or not names:
                continue
            try:
                vals = vec.detach().cpu().tolist() if hasattr(vec, 'detach') else list(vec)
            except Exception:
                continue
            n = min(len(names), len(vals))
            if n > 0:
                loader.feedback_losses(names[:n], vals[:n])

    # --- preview / merge ---
    def _forward_no_detail(self, in_src, in_dst):
        """和 AE_view 相同的前向，但临时把 DetailHead 摘掉（-c 分支「增强前」用）。

        返回的 pred_* 是解码器原始输出（skip 融合发生在 decoder 内部，仍然生效），
        不经过 detail 头加残差/裁剪。只供预览对比，不参与训练。
        """
        saved = {}
        for nm in ('detail_src', 'detail_dst', 'detail_head',
                   'fusion_src', 'fusion_dst', 'fusion_head'):
            if hasattr(self, nm):
                saved[nm] = getattr(self, nm)
                setattr(self, nm, None)
        try:
            if self.options.get('eager_mode', False):
                if 'df' in self.archi_type:
                    return self._forward_df(in_src, in_dst, True, False)
                return self._forward_liae(in_src, in_dst, True, False)
            with torch.cuda.amp.autocast(dtype=self._prec.autocast_dtype,
                        enabled=self._prec.autocast_dtype is not None):
                if 'df' in self.archi_type:
                    return self._forward_df(in_src, in_dst, True, False)
                return self._forward_liae(in_src, in_dst, True, False)
        finally:
            for nm, m in saved.items():
                setattr(self, nm, m)

    def AE_view(self, in_src, in_dst, want_pre=False, target_src=None, target_dst=None,
                in_srcm=None, in_dstm=None):
        """跑一遍前向，供预览使用。

        传入的是**训练输入**（generator 的 warped 输出，可能已含随机扭曲 / 随机遮挡 /
        随机噪点），而不是干净的目标图 —— 这样预览里的预测列才反映训练时真实看到的东西。
        （形参历史上叫 target_src/target_dst，容易误解，已更名。）

        want_pre=True 且模型是 -c 分支（detail_enhance）时，额外返回解码器原始输出
        （detail 头之前）：(src_pred, dst_pred, src_dst_pred) 或 None，用于增强前后对比。
        """
        in_src = self._np_to_torch(in_src)
        in_dst = self._np_to_torch(in_dst)

        with torch.no_grad():
            # XLA device 上不能用 torch.cuda.amp.autocast
            # 预览要用 pred_src_dst（SD 列），但不用 pred_src_dst_no_code_grad
            _in_sm = self._np_to_torch(in_srcm) if in_srcm is not None else None
            _in_dm = self._np_to_torch(in_dstm) if in_dstm is not None else None
            if self.options.get('eager_mode', False):
                if 'df' in self.archi_type:
                    fw = self._forward_df(in_src, in_dst, True, False, target_src, target_dst,
                                          in_srcm=_in_sm, in_dstm=_in_dm)
                else:
                    fw = self._forward_liae(in_src, in_dst, True, False, target_src, target_dst,
                                            in_srcm=_in_sm, in_dstm=_in_dm)
            else:
                with torch.cuda.amp.autocast(dtype=self._prec.autocast_dtype,
                            enabled=self._prec.autocast_dtype is not None):
                    if 'df' in self.archi_type:
                        fw = self._forward_df(in_src, in_dst, True, False, target_src, target_dst,
                                              in_srcm=_in_sm, in_dstm=_in_dm)
                    else:
                        fw = self._forward_liae(in_src, in_dst, True, False, target_src, target_dst,
                                                in_srcm=_in_sm, in_dstm=_in_dm)

        pred_src_src = fw['pred_src_src'].detach().cpu().float().numpy()
        pred_src_srcm = fw['pred_src_srcm'].detach().cpu().float().numpy()
        pred_dst_dst = fw['pred_dst_dst'].detach().cpu().float().numpy()
        pred_dst_dstm = fw['pred_dst_dstm'].detach().cpu().float().numpy()
        pred_src_dst = fw['pred_src_dst'].detach().cpu().float().numpy()
        pred_src_dstm = fw['pred_src_dstm'].detach().cpu().float().numpy()
        # 实验 H：保存「融合前」内层 DetailHead 输出，供「遮罩下」干净显示（无融合/无 halo）
        self._last_preview_inner = None
        try:
            if fw.get('pred_src_src_inner') is not None:
                self._last_preview_inner = (
                    fw['pred_src_src_inner'].detach().cpu().float().numpy(),
                    fw['pred_dst_dst_inner'].detach().cpu().float().numpy(),
                    (fw['pred_src_dst_inner'].detach().cpu().float().numpy()
                     if fw.get('pred_src_dst_inner') is not None else None),
                )
        except Exception:
            self._last_preview_inner = None

        _ret = (pred_src_src, pred_src_srcm, pred_dst_dst, pred_dst_dstm, pred_src_dst, pred_src_dstm)
        if not want_pre:
            return _ret
        _pre = None
        if getattr(self, 'detail_enhance', False):
            try:
                with torch.no_grad():
                    fw_pre = self._forward_no_detail(in_src, in_dst)
                _pre = (
                    fw_pre['pred_src_src'].detach().cpu().float().numpy(),
                    fw_pre['pred_dst_dst'].detach().cpu().float().numpy(),
                    (fw_pre['pred_src_dst'].detach().cpu().float().numpy()
                     if fw_pre.get('pred_src_dst') is not None else None),
                )
            except Exception:
                _pre = None
        return _ret + (_pre,)

    def onGetPreview(self, samples, for_history=False):
        # 冻结 decoder_dst（src-only）时 generate_next_samples 只返回一路样本，
        # last_sample 只有 1 项 —— 预览需要 2 路（dst 列 / 换脸输出列），
        # 下面按需向 dst 生成器补取一批（见 else 分支），只用于预览、不进训练。
        _sb = samples[0]
        if len(samples) > 1:
            _db = samples[1]
        else:
            # 冻结 dst 解码器时训练只取 src 一路（省 CPU），预览这里补取一批 dst 样本，
            # 让 4 列能显示：src 原图 / src 重建 / **dst 原图** / **换脸输出(dst-src)**。
            # 以前缺 dst 一路时直接拿 src 占位 → 后两列显示成 src / src-pred。
            _db = _sb
            _freeze_dd_pv = ('df' in self.archi_type) and bool(
                self.options.get('freeze_decoder_dst', False))
            if _freeze_dd_pv and not getattr(self, 'pretrain_single_decoder', False):
                try:
                    _gens = getattr(self, 'generator_list', None) or []
                    if len(_gens) > 1 and _gens[1].is_initialized():
                        _r = _gens[1].generate_next()
                        if _r is not None and len(_r) > 0:
                            _db = list(_r)
                            try:
                                _fl = list(getattr(self, 'last_filenames', None) or [])
                                if hasattr(_gens[1], 'get_last_filenames') and len(_fl) < 2:
                                    _fl.append(_gens[1].get_last_filenames())
                                    self.last_filenames = _fl
                            except Exception:
                                pass
                except Exception as _e:
                    io.log_info(f'[预览] 补取 dst 样本失败（dst 列退回 src 占位）：{type(_e).__name__}: {_e}')
        warped_src, target_src, target_srcm, target_srcm_em = _sb[:4]
        warped_dst, target_dst, target_dstm, target_dstm_em = _db[:4]
        # 可选输出项按 init 时记录的索引取：
        #   cast  = 偏色但无其它增强的原图 C（随机偏色开启时才有）
        #   clean = 不带 HSV 的干净原图（HSV 开启时才有）→ 预览 S/D 列要显示原图原色，
        #           而训练目标（target_src/target_dst）本身是「变色后的原图」。
        _cast_i = getattr(self, '_src_cast_idx', None)
        cast_src = _sb[_cast_i] if (_cast_i is not None and len(_sb) > _cast_i) else None
        _cast_i = getattr(self, '_dst_cast_idx', None)
        cast_dst = _db[_cast_i] if (_cast_i is not None and len(_db) > _cast_i) else None
        _clean_i = getattr(self, '_src_clean_idx', None)
        disp_src = _sb[_clean_i] if (_clean_i is not None and len(_sb) > _clean_i) else target_src
        _clean_i = getattr(self, '_dst_clean_idx', None)
        disp_dst = _db[_clean_i] if (_clean_i is not None and len(_db) > _clean_i) else target_dst

        # 实验 H：预览时 dst 用未扭曲的干净 dst（与 merge 实际输入一致），src 仍用训练输入；
        # 训练时 src/dst 仍然随机扭曲。
        _pv_dst = disp_dst if self.detail_enhance else warped_dst
        _isi = getattr(self, '_src_inmask_idx', None)
        _idi = getattr(self, '_dst_inmask_idx', None)
        _in_srcm_pv = _sb[_isi] if (_isi is not None and len(_sb) > _isi) else None
        _in_dstm_w = _db[_idi] if (_idi is not None and len(_db) > _idi) else None
        _in_dstm_pv = target_dstm if self.detail_enhance else _in_dstm_w
        _ae_ret = list(self.AE_view(warped_src, _pv_dst, want_pre=True,
                                     target_src=target_src, target_dst=target_dst,
                                     in_srcm=_in_srcm_pv, in_dstm=_in_dstm_pv))
        _pre_views = _ae_ret.pop() if len(_ae_ret) > 6 else None
        _ae_out = _ae_ret
        S, D = [np.clip(nn.to_data_format(x, 'NHWC', self.model_data_format), 0.0, 1.0) for x in (disp_src, disp_dst)]
        SS, SSM, DD, DDM, SD, SDM = [np.clip(nn.to_data_format(x, 'NHWC', self.model_data_format), 0.0, 1.0) for x in _ae_out]
        # 遮罩下用融合前 inner 输出 + 原始 mask，保证边缘干净不显示融合 halo
        _inner = getattr(self, '_last_preview_inner', None)
        if _inner is not None:
            try:
                _IS = np.clip(nn.to_data_format(_inner[0], 'NHWC', self.model_data_format), 0.0, 1.0)
                _ID = np.clip(nn.to_data_format(_inner[1], 'NHWC', self.model_data_format), 0.0, 1.0)
                _ISD = (np.clip(nn.to_data_format(_inner[2], 'NHWC', self.model_data_format), 0.0, 1.0)
                        if _inner[2] is not None else SD)
            except Exception:
                _IS, _ID, _ISD = SS, DD, SD
        else:
            _IS, _ID, _ISD = SS, DD, SD

        # Convert target masks to NHWC (1-channel masks)
        tgt_srcm_nhwc = nn.to_data_format(target_srcm, 'NHWC', self.model_data_format)
        tgt_dstm_nhwc = nn.to_data_format(target_dstm, 'NHWC', self.model_data_format)

        # Save 1-channel masks for preview compositing
        ssm_1ch = SSM.copy()
        ddm_1ch = DDM.copy()
        sdm_1ch = SDM.copy()

        DDM = np.repeat(DDM, 3, axis=-1)
        SDM = np.repeat(SDM, 3, axis=-1)

        target_srcm = tgt_srcm_nhwc
        target_dstm = tgt_dstm_nhwc

        n_samples = min(4, self.get_batch_size())

        WS = np.clip(nn.to_data_format(warped_src, 'NHWC', self.model_data_format), 0.0, 1.0)
        _pv_dst_np = disp_dst if self.detail_enhance else warped_dst
        WD = np.clip(nn.to_data_format(_pv_dst_np, 'NHWC', self.model_data_format), 0.0, 1.0)

        # 独立的预览调色算法（same = 跟随颜色模式）
        _pv_grade = str(self.options.get('preview_grade_alg', 'same') or 'same').strip().lower()
        if _pv_grade == 'same':
            _grade_alg = str(self.options.get('ct_mode', 'none') or 'none').strip().lower()
        else:
            _grade_alg = _pv_grade

        # ---- 随机偏色开启时，额外插入两组列 ----
        #   每组两列 = [ 偏色但无其它增强的原图 C , 经过 RCT 的 pred ]
        #   插入位置：src 组放在 src-pred 之后、dst 原图之前；
        #             dst 组放在 dst-pred 之后、dst-src 之前。
        #   冻结 dst 解码器时不给 dst 组（此时 dst 支路不参与训练）。
        from core.imagelib import reinhard_color_transfer as _rct_pv
        # dst 解码器不参与训练的情况有两种：显式冻结，以及「预训练单解码器」支路。
        # 后者以前没算进来 —— 预览仍显示 dst 那一列，而对应权重从没训过，
        # 看起来就是一块纯色（红/白），非常容易误判成"模型炸了"。
        _freeze_dst_pv = ('df' in self.archi_type) and (
            bool(self.options.get('freeze_decoder_dst', False))
            or bool(getattr(self, 'pretrain_single_decoder', False)))
        _cast_on_pv = ((str(getattr(self, 'random_color_alg', 'none')).lower() != 'none')
                       and (float(getattr(self, 'random_color_power', 0.0)) > 0.0))
        _show_src_cast = bool(_cast_on_pv and (cast_src is not None))
        _show_dst_cast = bool(_cast_on_pv and (not _freeze_dst_pv) and (cast_dst is not None))
        # dst 解码器被冻结时，它不参与训练、输出也不会变 —— 预览里没必要再占用一列
        _show_dst_pred = (not _freeze_dst_pv)

        # 嘴眼优先可视化：开启 eyes_mouth_prio 时，在「原始输入」行的输入图上
        # 用 1px 线框出嘴眼区域（就是 loss 里被额外加权的那一块）。
        _em_prio_on = bool(getattr(self, 'eyes_mouth_prio', False))
        _EM_COLOR_EYE = (0.0, 1.0, 0.0)      # BGR 纯绿 (0,255,0) = 眼睛范围
        _EM_COLOR_MOUTH = (1.0, 0.0, 0.0)    # BGR 纯蓝 (255,0,0) = 嘴巴范围
        _em_src = _em_dst = None
        if _em_prio_on:
            try:
                _em_src = nn.to_data_format(target_srcm_em, 'NHWC', self.model_data_format)
                _em_dst = nn.to_data_format(target_dstm_em, 'NHWC', self.model_data_format)
            except Exception:
                _em_src = _em_dst = None

        # 预览侧用 numpy 复刻同一套拆分与缩放
        def _em_split_np(em):
            m = np.asarray(em)[..., 0]
            # 与 torch 版同一区间：必须落在眼睛(≈0.46)与嘴巴(≈0.66)之间
            prof = m.reshape(m.shape[0], -1).sum(axis=1)
            Hh = m.shape[0]
            lo = int(Hh * 0.50); hi = max(lo + 1, int(Hh * 0.70))
            cut = lo + int(np.argmin(prof[lo:hi]))
            # 掩护：眼嘴两块在掩码里粘成一片时（剖面没有 0 行），argmin 可能切到
            # 嘴的下方 → 嘴巴那半一个 ≥0.5 像素都没有，预览里蓝框就凭空消失。
            # 在窗口里挑「两边都还剩像素」且剖面最小的切点；挑不到就保持原样。
            _on = (m >= 0.5)
            _cs = np.concatenate([[0], _on.sum(axis=1).cumsum()])
            _tot = int(_cs[-1])
            _best = None
            for c in range(lo, hi):
                if _cs[c] >= 50 and (_tot - _cs[c]) >= 50:
                    if _best is None or prof[c] < prof[_best]:
                        _best = c
            if _best is not None:
                cut = _best
            eyes = m.copy();  eyes[cut:, :] = 0
            mouth = m.copy(); mouth[:cut, :] = 0
            return eyes[..., None], mouth[..., None], cut

        # 预览侧用 numpy 复刻同一个缩放（3x3 迭代膨胀/腐蚀）
        def _em_scale_np(m, k):
            k = float(k)
            if abs(k - 1.0) < 1e-6:
                return m
            r = max(1, int(round(abs(k - 1.0) * 8.0 * (m.shape[0] / 256.0))))
            grow = k > 1.0
            cur = m.copy()
            for _ in range(r):
                nb = [cur]
                for sh, ax in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
                    nb.append(np.roll(cur, sh, axis=ax))
                cur = np.max(nb, axis=0) if grow else np.min(nb, axis=0)
            return cur

        def _em_draw(img, em, i):
            """按当前系数把眼睛(绿)/嘴巴(蓝)两块轮廓画到 img 上并返回新图。"""
            _ek2 = float(getattr(self, 'eyes_scale', 1.0) or 1.0)
            _mk2 = float(getattr(self, 'mouth_scale', 1.0) or 1.0)
            _ey, _mo, _ct = _em_split_np(em[i])
            _e = _em_scale_np(_ey, _ek2); _e[_ct:, :] = 0
            _m = _em_scale_np(_mo, _mk2); _m[:_ct, :] = 0
            _o = _em_outline(img, _e, _EM_COLOR_EYE)
            _o = _em_outline(_o, _m, _EM_COLOR_MOUTH)
            return _o

        def _em_outline(img, em, color=(0.0, 1.0, 0.0)):
            """把 em 掩码(阈值 0.5)的边界描成线，叠在 img 上返回新图。

            线宽 1px → 3px：前端预览图是 5 列×N 行拼图
            （约 2080×832），画面被缩到 ~0.3 倍显示，1px 线会被重采样
            压没/发虚 —— 看着就是「有时有有时没有」。加粗到 3px 后缩小也看得见。"""
            if em is None:
                return img
            m = (np.asarray(em)[..., 0] >= 0.5).astype(np.uint8)
            if int(m.sum()) == 0:
                return img
            up = np.zeros_like(m);    up[1:, :]  = m[:-1, :]
            dn = np.zeros_like(m);    dn[:-1, :] = m[1:, :]
            lf = np.zeros_like(m);    lf[:, 1:]  = m[:, :-1]
            rt = np.zeros_like(m);    rt[:, :-1] = m[:, 1:]
            edge = (m == 1) & ((up == 0) | (dn == 0) | (lf == 0) | (rt == 0))
            # 3x3 膨胀一遍 → 1px 线变 3px
            e2 = edge.copy()
            e2[1:, :] = e2[1:, :] | edge[:-1, :]
            e2[:-1, :] = e2[:-1, :] | edge[1:, :]
            e2[:, 1:] = e2[:, 1:] | edge[:, :-1]
            e2[:, :-1] = e2[:, :-1] | edge[:, 1:]
            out = np.array(img, copy=True)
            out[e2] = color
            return out

        C_S = (np.clip(nn.to_data_format(cast_src, 'NHWC', self.model_data_format), 0.0, 1.0)
               if _show_src_cast else None)
        C_D = (np.clip(nn.to_data_format(cast_dst, 'NHWC', self.model_data_format), 0.0, 1.0)
               if _show_dst_cast else None)
        # 调色：参考就是左边那列（偏色原图）。
        # 与「合并预览」行**共用同一个 _grade_alg**，这样你选 MT 时这里也是 MT，
        # 不会再出现"列里显示的是 RcT、标签写的是 mt"这种不一致。
        def _grade_pair(a, b):
            if _grade_alg in ('', 'none'):
                return np.clip(a, 0.0, 1.0)
            if _grade_alg == 'rct':
                return np.clip(_rct_pv(a, b), 0.0, 1.0)
            if _grade_alg == 'mt':
                from core.imagelib.color_transfer import match_tone_np as _mt_pv
                return np.clip(_mt_pv(a, b), 0.0, 1.0)
            from core import imagelib as _il_pv
            return np.clip(_il_pv.color_transfer(_grade_alg, a, b), 0.0, 1.0)

        RCT_SS = ([_grade_pair(SS[i], C_S[i]) for i in range(n_samples)] if _show_src_cast else None)
        RCT_DD = ([_grade_pair(DD[i], C_D[i]) for i in range(n_samples)] if _show_dst_cast else None)

        def _expand_cols(cols5, i):
            """按需插入/移除列，返回该行的列元组。
            冻结 dst 解码器时丢掉 dst pred（第 4 个元素）那一列。"""
            a, b, c, d, e = cols5
            out = [a, b]
            if _show_src_cast:
                out += [C_S[i], RCT_SS[i]]
            out += [c]
            if _show_dst_pred:
                out += [d]
            if _show_dst_cast:
                out += [C_D[i], RCT_DD[i]]
            out += [e]
            return tuple(out)

        _col_spec = ['src', 'src_loss']
        if _show_src_cast:
            _col_spec += ['cast', 'grade']
        _col_spec += ['dst']
        if _show_dst_pred:
            _col_spec += ['dst_loss']
        if _show_dst_cast:
            _col_spec += ['cast', 'grade']
        _col_spec += ['pred']
        self.last_preview_n_cols = len(_col_spec)
        self.last_preview_col_spec = _col_spec
        # 真实使用的调色算法名（标签上显示 "xxx pred"，不再写死 rct）
        self.last_preview_grade_name = _grade_alg if _grade_alg not in ('', 'none') else 'none'

        # (text labels rendered as HTML overlays in WebUI — not drawn on image)
        result = []

        # 1. 原图预览 - 5 columns: S, SS, D, DD, SD
        st = []
        for i in range(n_samples):
            # 嘴眼轮廓画在【未扭曲】的原图上 —— 与 target_*_em 掩码同一空间，必然对齐
            _s_vis, _d_vis = S[i], D[i]
            if _em_prio_on and _em_src is not None:
                _s_vis = _em_draw(S[i], _em_src, i)
                _d_vis = _em_draw(D[i], _em_dst, i)
            ar = _expand_cols((_s_vis, SS[i], _d_vis, DD[i], SD[i]), i)
            st.append(np.concatenate(ar, axis=1))
        result.append(('原图预览', np.concatenate(st, axis=0)))

        # 2. 遮罩下 — 5 columns, with masks
        #    src-pred 与同行的 dd-pred / sd 保持一致：直接乘上**模型预测的遮罩**
        #    （脸外压黑、脸内保留）。这样一行里各列的观感统一，
        #    而且左列是「目标 × 数据集遮罩」、本列是「pred × 模型遮罩」，
        #    两列直接对照就能看出遮罩范围差在哪。
        st = []
        for i in range(n_samples):
            SD_mask = DDM[i] * SDM[i] if self.face_type < FaceType.HEAD else SDM[i]
            # 实验 H：遮罩下使用融合前 inner pred × 原始 mask（不含 flow 融合/无 halo）
            ss_masked = np.clip(_IS[i] * ssm_1ch[i], 0.0, 1.0)
            ar = _expand_cols((S[i] * target_srcm[i], ss_masked, D[i] * target_dstm[i], _ID[i] * DDM[i], _ISD[i] * SD_mask), i)
            st.append(np.concatenate(ar, axis=1))
        result.append(('遮罩下', np.concatenate(st, axis=0)))

        # 3. 原始输入 — 5 columns: WS, SS, WD, DD, SD
        st = []
        for i in range(n_samples):
            # 这里【不画】嘴眼轮廓：本行是 WS/WD（已被随机扭曲），
            # 而 target_*_em 掩码永远在【未扭曲】的对齐空间，两者空间不一致会看着"错位"。
            # 轮廓画在「原图预览」行的 S/D 上（见该行），那里空间一致，必然对齐。
            ar = _expand_cols((WS[i], SS[i], WD[i], DD[i], SD[i]), i)
            st.append(np.concatenate(ar, axis=1))
        result.append(('原始输入', np.concatenate(st, axis=0)))

        # 4. 合并预览 — 5 columns: S, SS_composite, D, DD_composite, SD_composite
        # 对 SD 施加色彩迁移（参考 D），使预览更接近真实换脸效果。
        # 算法取自模型的「颜色模式」ct_mode，支持 none/rct/lct/mkl/idt/sot/lut。
        from core.imagelib import reinhard_color_transfer as _rct
        st = []
        for i in range(n_samples):
            if self.face_type < FaceType.HEAD:
                dst_merge_mask = tgt_dstm_nhwc[i] * ddm_1ch[i]
                src_merge_mask = target_srcm[i] * ssm_1ch[i]
            else:
                dst_merge_mask = tgt_dstm_nhwc[i]
                src_merge_mask = target_srcm[i]
            ss_composite = SS[i] * src_merge_mask + S[i] * (1.0 - src_merge_mask)
            dd_composite = DD[i] * dst_merge_mask + D[i] * (1.0 - dst_merge_mask)
            # 合成调色：这里跟随模型配置的「颜色模式」(ct_mode)，
            # 这样合并预览展示的就是你实际合成时会得到的效果。
            #   none -> 不调色；rct -> 带遮罩的 Reinhard（原行为）；
            #   lct / mkl / idt / sot / lut -> 走 core.imagelib.color_transfer 统一分发。
            if _grade_alg in ('', 'none'):
                _sd_graded = SD[i]
            elif _grade_alg == 'rct':
                _sd_graded = _rct(SD[i], D[i],
                                  target_mask=dst_merge_mask,
                                  source_mask=dst_merge_mask)
            elif _grade_alg == 'mt':
                # 截图那一版：遮罩加权、RGB 空间（把合成遮罩当成软权重传进去）
                from core.imagelib.color_transfer import match_tone_np as _mt
                _sd_graded = _mt(SD[i], D[i],
                                 src_mask=dst_merge_mask,
                                 trg_mask=dst_merge_mask)
            else:
                from core import imagelib as _il
                _sd_graded = np.clip(_il.color_transfer(_grade_alg, SD[i], D[i]), 0.0, 1.0)
            sd_composite = _sd_graded * dst_merge_mask + D[i] * (1.0 - dst_merge_mask)
            ar = _expand_cols((S[i], ss_composite, D[i], dd_composite, sd_composite), i)
            st.append(np.concatenate(ar, axis=1))
        result.append(('合并预览', np.concatenate(st, axis=0)))

        # 5. 增强前（仅 -c 分支）：解码器原始输出（DetailHead 加残差之前）。
        #    前端左键点 pred 列时拿这一张做「增强前 | 增强后」左右对比；列布局与
        #    「原图预览」完全一致（同样的 _expand_cols / n_samples），按格对齐取图。
        if _pre_views is not None and getattr(self, 'detail_enhance', False):
            try:
                _PS = np.clip(nn.to_data_format(_pre_views[0], 'NHWC', self.model_data_format), 0.0, 1.0)
                _PD = np.clip(nn.to_data_format(_pre_views[1], 'NHWC', self.model_data_format), 0.0, 1.0)
                _PSD = (np.clip(nn.to_data_format(_pre_views[2], 'NHWC', self.model_data_format), 0.0, 1.0)
                        if _pre_views[2] is not None else None)
                st = []
                for i in range(n_samples):
                    _sd_pre = _PSD[i] if _PSD is not None else (SD[i] * 0.0)
                    ar = _expand_cols((S[i], _PS[i], D[i], _PD[i], _sd_pre), i)
                    st.append(np.concatenate(ar, axis=1))
                result.append(('增强前', np.concatenate(st, axis=0)))
            except Exception:
                pass

        # Store per-column masks for GUI gradient compositing (遮罩下)
        col4_list = []
        for j in range(n_samples):
            if self.face_type < FaceType.HEAD:
                col4_list.append(ddm_1ch[j] * sdm_1ch[j])
            else:
                col4_list.append(sdm_1ch[j])
        self._preview_masks = {
            'col0': tgt_srcm_nhwc[:n_samples],
            'col2': tgt_dstm_nhwc[:n_samples],
            'col3': ddm_1ch[:n_samples],
            'col4': np.stack(col4_list, axis=0),
        }

        return result

    def AE_merge(self, warped_dst):
        warped_dst = self._np_to_torch(warped_dst)
        with torch.no_grad():
            _e, _sk = self._encode_with_skips(warped_dst)
            if 'df' in self.archi_type:
                dst_code = self.inter(_e)
                _fs = self._skip_delta(getattr(self, 'skip_src', None), _sk)
                _fd = self._skip_delta(getattr(self, 'skip_dst', None), _sk)
                pred_src_dst, pred_src_dstm, _mf_feat = self.decoder_src(dst_code, _fs, return_feat=True)
                if getattr(self, 'mask_unet_enabled', False):
                    pred_src_dstm = self._mask_unet_predict('src', pred_src_dst, pred_src_dstm, img_in=warped_dst)
                pred_dst_dst_pre, pred_dst_dstm = self.decoder_dst(dst_code, _fd)
                if getattr(self, 'mask_unet_enabled', False):
                    pred_dst_dstm = self._mask_unet_predict('dst', pred_dst_dst_pre, pred_dst_dstm, img_in=warped_dst)
                _delta_d = self._detail_delta(warped_dst, pred_dst_dst_pre, pred_src_dstm)
                pred_src_dst = self._detail(getattr(self, 'detail_src', None), pred_src_dst, pred_src_dstm, _mf_feat, _delta_d)
                pred_src_dst, pred_src_dstm = self._fusion_apply(
                    getattr(self, 'fusion_src', None), pred_src_dst, warped_dst, pred_src_dstm, _mf_feat,
                    input_mask=pred_dst_dstm, combine_mask=True)
                self._fusion_align(getattr(self, 'fusion_src', None))
            else:
                dst_code = _e
                dst_inter_b = self.inter_B(dst_code)
                dst_inter_ab = self.inter_AB(dst_code)
                dst_code_cat = torch.cat([dst_inter_b, dst_inter_ab], dim=1)
                src_dst_code_cat = torch.cat([dst_inter_ab, dst_inter_ab], dim=1)
                _sf = self._skip_delta(getattr(self, 'skip_fuse', None), _sk)
                pred_src_dst, pred_src_dstm, _mf_feat = self.decoder(src_dst_code_cat, _sf, return_feat=True)
                if getattr(self, 'mask_unet_enabled', False):
                    pred_src_dstm = self._mask_unet_predict('src', pred_src_dst, pred_src_dstm, img_in=warped_dst)
                pred_dst_dst_pre, pred_dst_dstm = self.decoder(dst_code_cat, _sf)
                if getattr(self, 'mask_unet_enabled', False):
                    pred_dst_dstm = self._mask_unet_predict('dst', pred_dst_dst_pre, pred_dst_dstm, img_in=warped_dst)
                _delta_d = self._detail_delta(warped_dst, pred_dst_dst_pre, pred_src_dstm)
                pred_src_dst = self._detail(getattr(self, 'detail_head', None), pred_src_dst, pred_src_dstm, _mf_feat, _delta_d)
                pred_src_dst, pred_src_dstm = self._fusion_apply(
                    getattr(self, 'fusion_head', None), pred_src_dst, warped_dst, pred_src_dstm, _mf_feat,
                    input_mask=pred_dst_dstm, combine_mask=True)
                self._fusion_align(getattr(self, 'fusion_head', None))

        return (
            pred_src_dst.detach().cpu().numpy(),
            pred_dst_dstm.detach().cpu().numpy(),
            pred_src_dstm.detach().cpu().numpy(),
        )

    def predictor_func(self, face=None):
        face = nn.to_data_format(face[None, ...], self.model_data_format, 'NHWC')
        bgr, mask_dst_dstm, mask_src_dstm = [
            nn.to_data_format(x, 'NHWC', self.model_data_format).astype(np.float32)
            for x in self.AE_merge(face)
        ]
        # 后处理偏移修正：硬编码归一化偏移量
        # 偏移方向: 左上（人脸偏左上方），归一化值 (-0.06, +0.22) 表示右移+下移
        # 可通过 options 中 output_shift_x / output_shift_y 覆盖
        bgr0, ms0, md0 = bgr[0], mask_src_dstm[0, ..., 0], mask_dst_dstm[0, ..., 0]
        res = self.resolution
        nx = float(self.options.get('output_shift_x', 0.100))
        ny = float(self.options.get('output_shift_y', 0.100))
        dx = nx * res / 2.0
        dy = ny * res / 2.0
        if abs(dx) > 0.5 or abs(dy) > 0.5:
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            bgr0 = cv2.warpAffine(bgr0, M, (res, res), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            ms0 = cv2.warpAffine(ms0, M, (res, res), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            md0 = cv2.warpAffine(md0, M, (res, res), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return bgr0, ms0, md0

    def get_MergerConfig(self):
        import merger

        return (
            self.predictor_func,
            (self.options['resolution'], self.options['resolution'], 3),
            merger.MergerConfigMasked(face_type=self.face_type, default_mode='overlay'),
        )


Model = SAEHDModel
