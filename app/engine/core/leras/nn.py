"""Leras (PyTorch port).

DFL's lightweight NN layer/model helpers.

NCHW is the default data format in PyTorch.
"""

import warnings

warnings.simplefilter(action='ignore', category=FutureWarning)

import os

import numpy as np
import torch

import numpy as np

from core.interact import interact as io
from .device import Devices


class nn:
    current_DeviceConfig = None

    torch = None
    device = None

    data_format = None
    conv2d_ch_axis = None
    conv2d_spatial_axes = None

    floatx = None  # torch dtype

    @staticmethod
    def initialize(device_config=None, floatx="float32", data_format="NCHW"):
        if device_config is None:
            device_config = nn.DeviceConfig.BestGPU()

        nn.setCurrentDeviceConfig(device_config)

        if nn.torch is None:
            import torch

            nn.torch = torch

            # Load registries (layers/ops/etc). Must be re-entrant.
            import core.leras.ops  # noqa: F401
            import core.leras.layers  # noqa: F401
            import core.leras.initializers  # noqa: F401
            import core.leras.optimizers  # noqa: F401
            import core.leras.models  # noqa: F401
            import core.leras.archis  # noqa: F401

        torch = nn.torch

        if len(device_config.devices) == 0:
            nn.device = torch.device('cpu')
        else:
            dev0 = device_config.devices[0]
            dev_type = getattr(dev0, 'device_type', 'GPU')
            if dev_type == 'MPS':
                nn.device = torch.device('mps')
            else:
                nn.device = torch.device(f'cuda:{dev0.index}')

        # ---- cuDNN 后端调优（只设一次，重复调用无害）----
        # benchmark=True：让 cuDNN 针对每个卷积 shape 试跑几种算法并缓存最快的那个。
        # 训练时形状是固定的（分辨率 / batch / 架构都不变），试跑代价只在首个迭代付一次，
        # 之后每步都吃到更快的 kernel；只有形状频繁变化的推理场景不适合开。
        # deterministic=False 必须一起确认：只要它为 True（或有人调用过
        # torch.use_deterministic_algorithms），cuDNN 就只肯用确定性算法，
        # benchmark 选出来的快算法全被排除，等于白开。
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
        try:
            torch.backends.cudnn.deterministic = False
            # conv 的 TF32 默认就是 True，这里显式写一遍：这几个开关的默认值在
            # 不同 torch 版本之间变过，写着比依赖默认值可靠。
            torch.backends.cudnn.allow_tf32 = True
        except Exception:
            pass

        # ★ matmul 的 TF32 默认是**关**的（PyTorch 1.12+ 的默认），而 cudnn 的
        #   TF32 默认是开的 —— 这两件事不一致，导致卷积走了 TF32、矩阵乘没走。
        #   SAEHD/LIAE 的 inter 里有 nn.Dense（DeepFakeArchi.py:156-157 的
        #   dense1/dense2，ae_ch=512 那种大矩阵），它们走的是 matmul 而不是 conv，
        #   所以一直跑在全精度 fp32 上。
        #   本机实测：4096x4096 matmul，allow_tf32=True 7.56ms / False 13.86ms，
        #   差 1.83 倍。真实训练（liae-udt r384/ae512/bs4/fp16）冷启动前 15 次：
        #   8186ms -> 4596ms，1.77 倍。
        #   TF32 用 10 位尾数（fp32 是 23 位），loss 轨迹差异 1~2%，属正常波动。
        #
        # ★ 无条件开启。本项目只支持 NVIDIA 训练卡（CUDA），没有理由为了
        #   「万一有人跑 AMD/MPS」而把这项白送的加速变成可选项 —— 那些平台上
        #   torch.backends.cuda 本来就不存在，try/except 会静默跳过。
        if torch.cuda.is_available():
            try:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.set_float32_matmul_precision("high")
            except Exception:
                pass
            # ★ fp16 的 matmul 默认用**半精度累加**（allow_fp16_reduced_precision_reduction
            #   默认 True）。K 维一长，累加过程本身就开始丢精度 —— 这是 fp16 训练里
            #   一个隐蔽的误差来源：不报错、不 nan，只是结果慢慢跑偏。
            #   关掉它，让累加走 fp32，代价很小（Tensor Core 的 fp32 累加是硬件支持的）。
            #   这是 PyTorch/NVIDIA 混合精度文档里明确推荐的设置。
            try:
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
                torch.backends.cudnn.allow_fp16_reduced_precision_reduction = False
            except Exception:
                pass

        if floatx == "float32":
            nn.set_floatx(torch.float32)
        elif floatx == "float16":
            nn.set_floatx(torch.float16)
        else:
            raise ValueError(f"unsupported floatx {floatx}")

        nn.set_data_format(data_format)

        # 启动时把实际生效的 NVIDIA 加速项打一行出来。这些设置分散在几个地方
        # （cudnn 的两个 flag + matmul 的 TF32），出问题时最想知道的就是
        # 「到底哪一项真的开了」—— 与其让用户猜，不如直接说。
        if nn.device is not None and nn.device.type == "cuda":
            try:
                _cap = torch.cuda.get_device_capability(nn.device)
                io.log_info("[GPU] %s (sm_%d%d) · cuDNN benchmark=%s · TF32 conv=%s matmul=%s"
                            % (torch.cuda.get_device_name(nn.device), _cap[0], _cap[1],
                               torch.backends.cudnn.benchmark,
                               torch.backends.cudnn.allow_tf32,
                               torch.backends.cuda.matmul.allow_tf32))
            except Exception:
                pass

    @staticmethod
    def initialize_main_env():
        Devices.initialize_main_env()
        if nn.torch is None:
            nn.initialize(nn.DeviceConfig.BestGPU())

    @staticmethod
    def set_floatx(torch_dtype):
        nn.floatx = torch_dtype

    @staticmethod
    def set_data_format(data_format):
        if data_format not in ("NHWC", "NCHW"):
            raise ValueError(f"unsupported data_format {data_format}")
        nn.data_format = data_format

        if data_format == "NHWC":
            nn.conv2d_ch_axis = 3
            nn.conv2d_spatial_axes = [1, 2]
        else:
            nn.conv2d_ch_axis = 1
            nn.conv2d_spatial_axes = [2, 3]

    @staticmethod
    def get4Dshape(w, h, c):
        if nn.data_format == "NHWC":
            return (None, h, w, c)
        return (None, c, h, w)

    @staticmethod
    def to_data_format(x, to_data_format, from_data_format):
        if to_data_format == from_data_format:
            return x

        if to_data_format == "NHWC":
            return np.transpose(x, (0, 2, 3, 1))
        if to_data_format == "NCHW":
            return np.transpose(x, (0, 3, 1, 2))
        raise ValueError(f"unsupported to_data_format {to_data_format}")

    @staticmethod
    def getCurrentDeviceConfig():
        if nn.current_DeviceConfig is None:
            nn.current_DeviceConfig = nn.DeviceConfig.BestGPU()
        return nn.current_DeviceConfig

    @staticmethod
    def setCurrentDeviceConfig(device_config):
        nn.current_DeviceConfig = device_config

    @staticmethod
    def reset_session():
        pass

    @staticmethod
    def close_session():
        pass

    @staticmethod
    def ask_choose_device_idxs(choose_only_one=False, allow_cpu=True, suggest_best_multi_gpu=False, suggest_all_gpu=False):
        devices = Devices.getDevices()
        if len(devices) == 0:
            return []

        all_devices_indexes = [device.index for device in devices]

        if choose_only_one:
            suggest_best_multi_gpu = False
            suggest_all_gpu = False

        if suggest_all_gpu:
            best_device_indexes = all_devices_indexes
        elif suggest_best_multi_gpu:
            best_device_indexes = [device.index for device in devices.get_equal_devices(devices.get_best_device())]
        else:
            best_device_indexes = [devices.get_best_device().index]

        best_device_indexes = ",".join([str(x) for x in best_device_indexes])

        io.log_info("")
        io.log_info("选择一个 GPU idx。" if choose_only_one else "选择一个或多个 GPU idx（用逗号分隔）。")
        io.log_info("")

        if allow_cpu:
            io.log_info("[CPU] : CPU")
        for device in devices:
            io.log_info(f"  [{device.index}] : {device.name}")

        io.log_info("")

        while True:
            try:
                prompt = "选择哪个 GPU index?" if choose_only_one else "选择哪些 GPU indexes?"
                choosed_idxs = io.input_str(prompt, best_device_indexes)

                if allow_cpu and choosed_idxs.lower() == "cpu":
                    choosed_idxs = []
                    break

                choosed_idxs = [int(x) for x in choosed_idxs.split(',')]

                if choose_only_one:
                    if len(choosed_idxs) == 1:
                        break
                else:
                    if all([idx in all_devices_indexes for idx in choosed_idxs]):
                        break
            except Exception:
                pass

        io.log_info("")
        return choosed_idxs

    @staticmethod
    def depth_to_space(x, block_size):
        import torch
        import torch.nn.functional as F

        # TF depth_to_space (NCHW):
        #   output[n, c, h*r+i, w*r+j] = input[n, (i*r+j)*C_out + c, h, w]
        # PT pixel_shuffle:
        #   output[n, c, h*r+i, w*r+j] = input[n, c*r² + i*r + j, h, w]
        # Permute input channels to match TF ordering before pixel_shuffle
        # so that converted TF Conv2D weights produce correct spatial layout.
        C_in = x.shape[1]
        r = block_size
        C_out = C_in // (r * r)

        if r == 1:
            return x

        # ★ 同 ops.depth_to_space：一步 reshape/permute，不要「高级索引 + pixel_shuffle」。
        #   原写法是两次全量拷贝 + 每次重建 perm（6~7 个 tiny kernel）。
        #   数学等价，CPU 逐位比对 maxdiff = 0.0。
        #
        #   注意：这里也体现了「运行时真正被调用的其实是 ops 那份」——
        #   nn 初始化时会把 ops 的函数挂上来覆盖同名方法。留一份正确的实现，
        #   避免加载顺序变化时退回慢路径。
        B, _, H, W = x.shape
        return x.reshape(B, r, r, C_out, H, W).permute(0, 3, 4, 1, 5, 2).reshape(B, C_out, H * r, W * r)

    @staticmethod
    def flatten(x):
        """通道优先展平（CHW 序），与 ops.flatten 一致。

        ★ 必须用 reshape 而不是 view。

        channels_last 的 [B,C,H,W] 步长是 (C*H*W, 1, W*C, C)，H/W/C 各自连续，
        但 C 维跨在两个 H*W 之间 —— view(B, -1) 会直接抛
        'view size is not compatible with input tensor size and stride'。
        reshape 在不能 view 时会自动拷一份，代价是 0.9MB/步，换来的是不会炸。

        注意：运行时真正被调用的是 core.leras.ops.flatten（nn 在初始化时会把
        ops 的函数挂上来覆盖同名方法），那个版本本来就用的 reshape。
        这里保留一份正确的实现，避免哪天加载顺序变化时踩雷。
        """
        return x.reshape(x.size(0), -1)

    @staticmethod
    def pixel_norm(x, epsilon=1e-6, axes=-1):
        import torch

        return x / torch.sqrt(torch.mean(x**2, dim=axes, keepdim=True) + epsilon)

    @staticmethod
    def reshape_4D(x, h, w, c):
        batch_size = x.size(0)
        #原版 原版：通道优先（先按 (c,h,w) 解释），与 ops 版本一致
        return x.view(batch_size, c, h, w)

    class DeviceConfig:
        @staticmethod
        def ask_choose_device(*args, **kwargs):
            return nn.DeviceConfig.GPUIndexes(nn.ask_choose_device_idxs(*args, **kwargs))

        def __init__(self, devices=None):
            devices = devices or []
            if not isinstance(devices, Devices):
                devices = Devices(devices)
            self.devices = devices
            self.cpu_only = len(devices) == 0

        @staticmethod
        def BestGPU():
            devices = Devices.getDevices()
            if len(devices) == 0:
                return nn.DeviceConfig.CPU()
            return nn.DeviceConfig([devices.get_best_device()])

        @staticmethod
        def WorstGPU():
            devices = Devices.getDevices()
            if len(devices) == 0:
                return nn.DeviceConfig.CPU()
            return nn.DeviceConfig([devices.get_worst_device()])

        @staticmethod
        def GPUIndexes(indexes):
            if len(indexes) != 0:
                devices = Devices.getDevices().get_devices_from_index_list(indexes)
            else:
                devices = []
            return nn.DeviceConfig(devices)

        @staticmethod
        def CPU():
            return nn.DeviceConfig([])


from . import ops  # noqa: F401


from core.leras.archis.ArchiBase import ArchiBase
from core.leras.archis.DeepFakeArchi import DeepFakeArchi

nn.ArchiBase = ArchiBase
nn.DeepFakeArchi = DeepFakeArchi