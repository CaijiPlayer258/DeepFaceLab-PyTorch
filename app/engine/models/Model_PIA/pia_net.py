# -*- coding: utf-8 -*-
"""PIA —— SimSwap 结构（官方 Generator_Adain_Upsample）+ 模型内可学习身份向量。

网络定义逐层照搬 SimSwap（neuralchen/SimSwap, models/fs_networks.py）：
    Generator_Adain_Upsample(input_nc=3, output_nc=3, latent_size=512, n_blocks=9, deep=False)
      first_layer → down1 → down2 → down3 → 9 × ResnetBlock_Adain → up3 → up2 → up1 → last_layer
    每个 ResnetBlock_Adain 的 style = ApplyStyle：Linear(512 → 2·C) 出 gamma/beta，逐通道仿射。

和 SimSwap 的差别：
  · SimSwap 的 latent 是 ArcFace(source 图) 现算的外部向量；
    这里 latent 是模型内的可学习向量（IDVector: id_src / id_dst），推理只喂 DST 一张图；
  · 没有 mask 输出（合成用 XSeg 等外部遮罩）。

权重：键名结构与官方 simswap_256.pth 完全一致，可直接 load_state_dict。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as torch_nn
import torch.nn.functional as F
from contextlib import nullcontext

from core.leras.nn import nn


class InstanceNorm(torch_nn.Module):
    """SimSwap 的 InstanceNorm（无参数，按通道均值/方差归一化）。"""

    def __init__(self, epsilon=1e-8):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, x):
        x = x - torch.mean(x, (2, 3), True)
        tmp = torch.mul(x, x)
        tmp = torch.rsqrt(torch.mean(tmp, (2, 3), True) + self.epsilon)
        return x * tmp


class ApplyStyle(torch_nn.Module):
    """SimSwap 的 ApplyStyle：latent → Linear → gamma/beta 逐通道仿射。"""

    def __init__(self, latent_size, channels):
        super().__init__()
        self.linear = torch_nn.Linear(latent_size, channels * 2)

    def forward(self, x, latent):
        style = self.linear(latent)
        shape = [-1, 2, x.size(1), 1, 1]
        style = style.view(shape)
        return x * (style[:, 0] * 1 + 1.0) + style[:, 1] * 1


class ResnetBlock_Adain(torch_nn.Module):
    """SimSwap 的 ResnetBlock_Adain：conv → InstanceNorm → ApplyStyle → act → conv → ... → 残差。"""

    def __init__(self, dim, latent_size, padding_type, activation=torch_nn.ReLU(True)):
        super().__init__()

        p = 0
        conv1 = []
        if padding_type == 'reflect':
            conv1 += [torch_nn.ReflectionPad2d(1)]
        elif padding_type == 'replicate':
            conv1 += [torch_nn.ReplicationPad2d(1)]
        elif padding_type == 'zero':
            p = 1
        else:
            raise NotImplementedError('padding [%s] is not implemented' % padding_type)
        conv1 += [torch_nn.Conv2d(dim, dim, kernel_size=3, padding=p), InstanceNorm()]
        self.conv1 = torch_nn.Sequential(*conv1)
        self.style1 = ApplyStyle(latent_size, dim)
        self.act1 = activation

        p = 0
        conv2 = []
        if padding_type == 'reflect':
            conv2 += [torch_nn.ReflectionPad2d(1)]
        elif padding_type == 'replicate':
            conv2 += [torch_nn.ReplicationPad2d(1)]
        elif padding_type == 'zero':
            p = 1
        else:
            raise NotImplementedError('padding [%s] is not implemented' % padding_type)
        conv2 += [torch_nn.Conv2d(dim, dim, kernel_size=3, padding=p), InstanceNorm()]
        self.conv2 = torch_nn.Sequential(*conv2)
        self.style2 = ApplyStyle(latent_size, dim)

    def forward(self, x, dlatents_in_slice):
        y = self.conv1(x)
        y = self.style1(y, dlatents_in_slice)
        y = self.act1(y)
        y = self.conv2(y)
        y = self.style2(y, dlatents_in_slice)
        return x + y


class SimSwapGenerator(nn.Saveable, torch_nn.Module):
    """SimSwap 的 Generator_Adain_Upsample（n_blocks=9, deep=False 与 256 权重一致）。

    get_weights 返回 list(parameters()) → Saveable 的存/读接口（.pth zip）直接可用。
    """

    def __init__(self, input_nc=3, output_nc=3, latent_size=512, n_blocks=9, deep=False):
        torch_nn.Module.__init__(self)
        nn.Saveable.__init__(self, name='generator')
        activation = torch_nn.ReLU(True)
        norm_layer = torch_nn.BatchNorm2d
        padding_type = 'reflect'
        self.deep = deep

        self.first_layer = torch_nn.Sequential(
            torch_nn.ReflectionPad2d(3),
            torch_nn.Conv2d(input_nc, 64, kernel_size=7, padding=0),
            norm_layer(64), activation)
        self.down1 = torch_nn.Sequential(
            torch_nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            norm_layer(128), activation)
        self.down2 = torch_nn.Sequential(
            torch_nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            norm_layer(256), activation)
        self.down3 = torch_nn.Sequential(
            torch_nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1),
            norm_layer(512), activation)
        if self.deep:
            self.down4 = torch_nn.Sequential(
                torch_nn.Conv2d(512, 512, kernel_size=3, stride=2, padding=1),
                norm_layer(512), activation)

        BN = []
        for _ in range(int(n_blocks)):
            BN.append(ResnetBlock_Adain(512, latent_size=latent_size,
                                        padding_type=padding_type, activation=activation))
        self.BottleNeck = torch_nn.Sequential(*BN)

        if self.deep:
            self.up4 = torch_nn.Sequential(
                torch_nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                torch_nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
                norm_layer(512), activation)
        self.up3 = torch_nn.Sequential(
            torch_nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            torch_nn.Conv2d(512, 256, kernel_size=3, stride=1, padding=1),
            norm_layer(256), activation)
        self.up2 = torch_nn.Sequential(
            torch_nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            torch_nn.Conv2d(256, 128, kernel_size=3, stride=1, padding=1),
            norm_layer(128), activation)
        self.up1 = torch_nn.Sequential(
            torch_nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            torch_nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1),
            norm_layer(64), activation)
        self.last_layer = torch_nn.Sequential(
            torch_nn.ReflectionPad2d(3),
            torch_nn.Conv2d(64, output_nc, kernel_size=7, padding=0),
            torch_nn.Tanh())

    def forward(self, input, dlatents):
        x = self.first_layer(input)
        x = self.down1(x)
        x = self.down2(x)
        x = self.down3(x)
        if self.deep:
            x = self.down4(x)
        for i in range(len(self.BottleNeck)):
            x = self.BottleNeck[i](x, dlatents)
        if self.deep:
            x = self.up4(x)
        x = self.up3(x)
        x = self.up2(x)
        x = self.up1(x)
        x = self.last_layer(x)
        x = (x + 1) / 2
        return x

    def get_weights(self):
        return list(self.parameters())


class IDVector(nn.Saveable, torch_nn.Module):
    """可学习的身份向量（SimSwap 的 latent 换成模型参数）。"""

    def __init__(self, dim=512, name='id'):
        torch_nn.Module.__init__(self)
        nn.Saveable.__init__(self, name=name)
        self.v = torch_nn.Parameter(torch.zeros(dim))
        torch_nn.init.normal_(self.v, mean=0.0, std=0.01)

    def forward(self):
        # 始终返回单位向量：SimSwap 的 latent（ArcFace 输出）都是 L2 归一化的，
        # 不归一化的话优化器会把范数拉大（实测到 7.2）来换身份相似度 →
        # AdaIN style 放大 → 画面严重过饱和（皮肤通红）。归一化后颜色回到正常。
        return F.normalize(self.v.view(1, -1), dim=1)

    def get_weights(self):
        return [self.v]


class ArcFaceTorch:
    """冻结的 ArcFace（arcface_mbf.onnx → torch），只用于身份损失。

    输入：NCHW、BGR、0..1（DFL 的 target / pred 就是这个格式）。
    预处理与 FacesetProcessor.Filter.ArcFaceONNXExtractor 一致：
      BGR→RGB → resize 112 → (x/255−0.5)/0.5 → CHW
    输出：L2 归一化的 512 维 embedding。
    """

    def __init__(self, onnx_path):
        import onnx
        from onnx2torch import convert
        # 注意：convert(path) 会在 onnx 同目录写临时文件（weights 目录可能只读），
        # 走 convert(onnx.load(path)) 则完全在内存里完成。
        net = convert(onnx.load(str(onnx_path)))
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        self.net = net

    def to(self, device):
        self.net = self.net.to(device)
        return self

    def embed(self, img, interp_mode='bilinear'):
        x = img.float()
        x = x[:, [2, 1, 0], :, :]                       # BGR → RGB
        x = F.interpolate(x, size=(112, 112), mode=interp_mode, align_corners=False)
        x = (x - 0.5) / 0.5
        ctx = torch.cuda.amp.autocast(enabled=False) if x.is_cuda else nullcontext()
        with ctx:
            e = self.net(x)
        return F.normalize(e, dim=1)


def load_simswap_state(generator, pth_path):
    """把官方 SimSwap 的 simswap_256.pth 灌进 SimSwapGenerator（键名一致，直接 load）。"""
    st = torch.load(str(pth_path), map_location='cpu')
    if isinstance(st, dict) and 'state_dict' in st and 'first_layer.1.weight' not in st:
        st = st['state_dict']
    missing, unexpected = generator.load_state_dict(st, strict=False)
    return list(missing), list(unexpected)


class SimSwapDiscriminator(nn.Saveable, torch_nn.Module):
    """SimSwap 官方 fs_networks.Discriminator（逐层照抄）。

    forward 返回 6 个张量：[down1, down2, down3, down4, conv1, conv2]，
    前 5 个用于 feature matching，最后一个是 logits（hinge，无 sigmoid）。
    """

    def __init__(self, input_nc=3, use_sigmoid=False):
        torch_nn.Module.__init__(self)
        nn.Saveable.__init__(self, name='discriminator')
        kw = 4
        padw = 1
        norm_layer = torch_nn.BatchNorm2d
        self.down1 = torch_nn.Sequential(
            torch_nn.Conv2d(input_nc, 64, kernel_size=kw, stride=2, padding=padw),
            torch_nn.LeakyReLU(0.2, True))
        self.down2 = torch_nn.Sequential(
            torch_nn.Conv2d(64, 128, kernel_size=kw, stride=2, padding=padw),
            norm_layer(128), torch_nn.LeakyReLU(0.2, True))
        self.down3 = torch_nn.Sequential(
            torch_nn.Conv2d(128, 256, kernel_size=kw, stride=2, padding=padw),
            norm_layer(256), torch_nn.LeakyReLU(0.2, True))
        self.down4 = torch_nn.Sequential(
            torch_nn.Conv2d(256, 512, kernel_size=kw, stride=2, padding=padw),
            norm_layer(512), torch_nn.LeakyReLU(0.2, True))
        self.conv1 = torch_nn.Sequential(
            torch_nn.Conv2d(512, 512, kernel_size=kw, stride=1, padding=padw),
            norm_layer(512), torch_nn.LeakyReLU(0.2, True))
        if use_sigmoid:
            self.conv2 = torch_nn.Sequential(
                torch_nn.Conv2d(512, 1, kernel_size=kw, stride=1, padding=padw),
                torch_nn.Sigmoid())
        else:
            self.conv2 = torch_nn.Sequential(
                torch_nn.Conv2d(512, 1, kernel_size=kw, stride=1, padding=padw))

    def forward(self, input):
        out = []
        x = self.down1(input); out.append(x)
        x = self.down2(x); out.append(x)
        x = self.down3(x); out.append(x)
        x = self.down4(x); out.append(x)
        x = self.conv1(x); out.append(x)
        x = self.conv2(x); out.append(x)
        return out

    def get_weights(self):
        return list(self.parameters())


class SimSwapPairs:
    """SimSwap 配方的取样器：同身份两张图（img_att 几何输入，img_id latent 来源）。

    pretrain_pak 是扁平的 faceset.pak（无身份标签），同身份配对靠 ArcFace 近邻表
    （<pak>_nn.npz，由 app/tools/pia_identities.py 生成）：
    每张图存 top-K 个余弦 >= thr 的近邻；取样随机挑 i，再从 i 的近邻里挑 j。
    返回 NCHW、BGR、0..1 的 float32（与 DFL sample 的 data_format 一致）。
    """

    def __init__(self, pak_dir, nn_npz, resolution=224, batch_size=4, seed=1234):
        from samplelib.PackedFaceset import PackedFaceset
        from pathlib import Path as _P
        self.samples = PackedFaceset.load(_P(pak_dir))
        d = np.load(str(nn_npz))
        self.nb = d['neighbors']
        self.res = int(resolution)
        self.bs = int(batch_size)
        self.rng = np.random.default_rng(seed)
        self.valid = np.where(self.nb[:, 0] >= 0)[0]
        self._cache = {}

    def _load(self, i):
        import cv2 as _cv2
        img = self._cache.get(i)
        if img is None:
            raw = self.samples[i].read_raw_file()
            img = _cv2.imdecode(np.frombuffer(raw, np.uint8), _cv2.IMREAD_COLOR)
            if img is None:
                img = np.zeros((self.res, self.res, 3), np.uint8)
            if img.shape[0] != self.res or img.shape[1] != self.res:
                img = _cv2.resize(img, (self.res, self.res), interpolation=_cv2.INTER_LINEAR)
            img = (img.astype(np.float32) / 255.0).transpose(2, 0, 1)
            self._cache[i] = img
            if len(self._cache) > 1024:
                self._cache.pop(next(iter(self._cache)))
        return img

    def next_batch(self):
        ids = self.rng.choice(self.valid, size=self.bs, replace=False)
        att, idv = [], []
        for i in ids:
            cand = self.nb[int(i)]
            cand = cand[cand >= 0]
            j = int(cand[self.rng.integers(len(cand))])
            att.append(self._load(int(i)))
            idv.append(self._load(j))
        return np.stack(att, 0), np.stack(idv, 0)



def _ensure_pg_path():
    import os as _os
    import sys as _sys
    _here = _os.path.dirname(_os.path.abspath(__file__))
    if _here not in _sys.path:
        _sys.path.insert(0, _here)


class SimSwapProjectedD(nn.Saveable, torch_nn.Module):
    """SimSwap train.py 用的 ProjectedDiscriminator（pg_modules 原样搬过来）。

    冻结的 timm tf_efficientnet_lite0 特征网络 + 随机投射（CSM）+ 4 个尺度 mini disc。
      forward(x, c) -> (logits [B, N], backbone_features)
      get_feature(x) -> backbone features dict（键 '0'..'3'）
    """

    def __init__(self, diffaug=False, interp224=False):
        torch_nn.Module.__init__(self)
        nn.Saveable.__init__(self, name='netD')
        _ensure_pg_path()
        from pg_modules.projected_discriminator import ProjectedDiscriminator
        self.net = ProjectedDiscriminator(diffaug=diffaug, interp224=interp224, **{})
        for _p in self.net.feature_network.parameters():
            _p.requires_grad_(False)

    def train(self, mode=True):
        self.net.train(mode)
        return self

    def eval(self):
        self.net.train(False)
        return self

    def forward(self, x, c=None):
        return self.net(x, c)

    def get_feature(self, x):
        return self.net.get_feature(x)

    def get_trainable(self):
        return [p for p in self.net.parameters() if p.requires_grad]

    def get_weights(self):
        return list(self.net.parameters())



class IDAdapter(nn.Saveable, torch_nn.Module):
    """dst 条件化身份映射（可训练）：latent = normalize(id_src + MLP(ArcFace(dst)))。

    解决「单个 id_src 向量把所有 dst 平均成同一个方向」的问题：
      · 输入 dst 的 ArcFace embedding（512）
      · MLP 输出 512 维偏移，叠在基础 id 向量上，再 L2 归一化（保持 ArcFace 分布，
        避免之前范数被拉大 → AdaIN style 放大 → 过饱和）
    fc2 初始化为 0 → 起点正好等于旧的固定向量行为。
    """

    def __init__(self, dim=512, hidden=512, name='id_adapter'):
        torch_nn.Module.__init__(self)
        nn.Saveable.__init__(self, name=name)
        self.fc1 = torch_nn.Linear(dim, hidden)
        self.fc2 = torch_nn.Linear(hidden, dim)
        torch_nn.init.zeros_(self.fc2.weight)
        torch_nn.init.zeros_(self.fc2.bias)

    def forward(self, e_dst):
        return self.fc2(torch_nn.functional.relu(self.fc1(e_dst)))

    def get_weights(self):
        return list(self.parameters())



class IDMatcher(nn.Saveable, torch_nn.Module):
    """dst 条件化的 src 身份模板匹配器。

    模板库 = haixiu7 的 ArcFace embedding 做 k-means 得到的 N 个原型（覆盖不同角度/表情）。
    forward(e_dst)：e_dst → score 线性头 → softmax 权重 → 模板加权和 → L2 归一化 → latent。
    score 头初始化为 0 → 起步是「模板平均」，训练过程中学会按 dst 选最合适的模板。
    """

    def __init__(self, dim=512, n_templates=64, name='id_matcher'):
        torch_nn.Module.__init__(self)
        nn.Saveable.__init__(self, name=name)
        # 模板是固定原型（k-means 中心，不可训）——可训的只有 score 线性头
        self.register_buffer('templates', torch.randn(n_templates, dim) * 0.01)
        self.score = torch_nn.Linear(dim, n_templates)
        torch_nn.init.zeros_(self.score.weight)
        torch_nn.init.zeros_(self.score.bias)

    def forward(self, e_dst, return_w=False):
        logits = self.score(e_dst)
        w = torch_nn.functional.softmax(logits, dim=1)
        lat = w @ self.templates
        lat = torch_nn.functional.normalize(lat, dim=1)
        if return_w:
            return lat, w
        return lat

    def get_weights(self):
        return list(self.parameters())

