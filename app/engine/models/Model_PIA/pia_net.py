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
        return self.v.view(1, -1)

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

    def embed(self, img):
        x = img.float()
        x = x[:, [2, 1, 0], :, :]                       # BGR → RGB
        x = F.interpolate(x, size=(112, 112), mode='bilinear', align_corners=False)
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
