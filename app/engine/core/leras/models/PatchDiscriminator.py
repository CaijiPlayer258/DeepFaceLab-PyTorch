import numpy as np
import torch
import torch.nn.functional as F
from core.leras import nn

patch_discriminator_kernels = \
    { 1  : (512, [ [1,1] ]),
      2  : (512, [ [2,1] ]),
      3  : (512, [ [2,1], [2,1] ]),
      4  : (512, [ [2,2], [2,2] ]),
      5  : (512, [ [3,2], [2,2] ]),
      6  : (512, [ [4,2], [2,2] ]),
      7  : (512, [ [3,2], [3,2] ]),
      8  : (512, [ [4,2], [3,2] ]),
      9  : (512, [ [3,2], [4,2] ]),
      10 : (512, [ [4,2], [4,2] ]),
      11 : (512, [ [3,2], [3,2], [2,1] ]),
      12 : (512, [ [4,2], [3,2], [2,1] ]),
      13 : (512, [ [3,2], [4,2], [2,1] ]),
      14 : (512, [ [4,2], [4,2], [2,1] ]),
      15 : (512, [ [3,2], [3,2], [3,1] ]),
      16 : (512, [ [4,2], [3,2], [3,1] ]),
      17 : (512, [ [3,2], [4,2], [3,1] ]),
      18 : (512, [ [4,2], [4,2], [3,1] ]),
      19 : (512, [ [3,2], [3,2], [4,1] ]),
      20 : (512, [ [4,2], [3,2], [4,1] ]),
      21 : (512, [ [3,2], [4,2], [4,1] ]),
      22 : (512, [ [4,2], [4,2], [4,1] ]),
      23 : (256, [ [3,2], [3,2], [3,2], [2,1] ]),
      24 : (256, [ [4,2], [3,2], [3,2], [2,1] ]),
      25 : (256, [ [3,2], [4,2], [3,2], [2,1] ]),
      26 : (256, [ [4,2], [4,2], [3,2], [2,1] ]),
      27 : (256, [ [3,2], [4,2], [4,2], [2,1] ]),
      28 : (256, [ [4,2], [3,2], [4,2], [2,1] ]),
      29 : (256, [ [3,2], [4,2], [4,2], [2,1] ]),
      30 : (256, [ [4,2], [4,2], [4,2], [2,1] ]),
      31 : (256, [ [3,2], [3,2], [3,2], [3,1] ]),
      32 : (256, [ [4,2], [3,2], [3,2], [3,1] ]),
      33 : (256, [ [3,2], [4,2], [3,2], [3,1] ]),
      34 : (256, [ [4,2], [4,2], [3,2], [3,1] ]),
      35 : (256, [ [3,2], [4,2], [4,2], [3,1] ]),
      36 : (256, [ [4,2], [3,2], [4,2], [3,1] ]),
      37 : (256, [ [3,2], [4,2], [4,2], [3,1] ]),
      38 : (256, [ [4,2], [4,2], [4,2], [3,1] ]),
      39 : (256, [ [3,2], [3,2], [3,2], [4,1] ]),
      40 : (256, [ [4,2], [3,2], [3,2], [4,1] ]),
      41 : (256, [ [3,2], [4,2], [3,2], [4,1] ]),
      42 : (256, [ [4,2], [4,2], [3,2], [4,1] ]),
      43 : (256, [ [3,2], [4,2], [4,2], [4,1] ]),
      44 : (256, [ [4,2], [3,2], [4,2], [4,1] ]),
      45 : (256, [ [3,2], [4,2], [4,2], [4,1] ]),
      46 : (256, [ [4,2], [4,2], [4,2], [4,1] ]),
    }


class PatchDiscriminator(nn.ModelBase):
    def on_build(self, patch_size, in_ch, base_ch=None, conv_kernel_initializer=None):
        suggested_base_ch, kernels_strides = patch_discriminator_kernels[patch_size]

        if base_ch is None:
            base_ch = suggested_base_ch

        prev_ch = in_ch
        self.convs = []
        for i, (kernel_size, strides) in enumerate(kernels_strides):
            cur_ch = base_ch * min( (2**i), 8 )

            self.convs.append ( nn.Conv2D( prev_ch, cur_ch, kernel_size=kernel_size, strides=strides, padding='SAME', kernel_initializer=conv_kernel_initializer) )
            prev_ch = cur_ch

        self.out_conv =  nn.Conv2D( prev_ch, 1, kernel_size=1, padding='VALID', kernel_initializer=conv_kernel_initializer)

    def forward(self, x):
        for conv in self.convs:
            x = F.leaky_relu( conv(x), 0.1 )
        return self.out_conv(x)

nn.PatchDiscriminator = PatchDiscriminator

# ── 判别器参数的全部接口（给以后的人） ──
#
# ⚠ 一定要用 get_weights()，**不要**用 .parameters() / .state_dict()：
#
#   get_weights()      : 36 张量 / 18,323,230 元素   ← 全部
#   .parameters()      :  8 张量 /    263,290 元素   ← 漏 28 个、98.6%
#
# 原因：UNetPatchDiscriminator.on_build 里 `self.convs = []` / `self.upconvs = []`
# 是**普通 Python list**，append 进去的 Conv2D 不会进 torch 的 _modules，所以
# .parameters() / .to() / .state_dict() / torch.save() / clip_grad_norm_(d.parameters())
# 全都看不见它们。
#
# 现在没出事，只因为本仓库一律走 get_layers() / get_weights()。谁以后写
#   torch.optim.Adam(d.parameters())
# 就会静默冻结判别器 98.6% 的参数 —— 症状和「loss 里 detach 掉生成侧」一样：
# d_gan 单向狂奔到几千，g_gan 恒 0，而权重统计一切正常。

class UNetPatchDiscriminator(nn.ModelBase):
    """
    Inspired by https://arxiv.org/abs/2002.12655 "A U-Net Based Discriminator for Generative Adversarial Networks"
    """
    def calc_receptive_field_size(self, layers):
        """
        result the same as https://fomoro.com/research/article/receptive-field-calculatorindex.html
        """
        rf = 0
        ts = 1
        for i, (k, s) in enumerate(layers):
            if i == 0:
                rf = k
            else:
                rf += (k-1)*ts
            ts *= s
        return rf

    def find_archi(self, target_patch_size, max_layers=9):
        """
        Find the best configuration of layers using only 3x3 convs for target patch size
        """
        s = {}
        for layers_count in range(1,max_layers+1):
            val = 1 << (layers_count-1)
            while True:
                val -= 1

                layers = []
                sum_st = 0
                layers.append ( [3, 2])
                sum_st += 2
                for i in range(layers_count-1):
                    st = 1 + (1 if val & (1 << i) !=0 else 0 )
                    layers.append ( [3, st ])
                    sum_st += st                

                rf = self.calc_receptive_field_size(layers)

                s_rf = s.get(rf, None)
                if s_rf is None:
                    s[rf] = (layers_count, sum_st, layers)
                else:
                    if layers_count < s_rf[0] or \
                    ( layers_count == s_rf[0] and sum_st > s_rf[1] ):
                        s[rf] = (layers_count, sum_st, layers)

                if val == 0:
                    break

        x = sorted(list(s.keys()))
        q=x[np.abs(np.array(x)-target_patch_size).argmin()]
        return s[q][2]

    def on_build(self, patch_size, in_ch, base_ch = 16, use_fp16 = False):
        self.use_fp16 = use_fp16
        conv_dtype = torch.float16 if use_fp16 else torch.float32 
        
        class ResidualBlock(nn.ModelBase):
            def on_build(self, ch, kernel_size=3 ):
                self.conv1 = nn.Conv2D( ch, ch, kernel_size=kernel_size, padding='SAME', use_wscale=True, dtype=conv_dtype)
                self.conv2 = nn.Conv2D( ch, ch, kernel_size=kernel_size, padding='SAME', use_wscale=True, dtype=conv_dtype)

            def forward(self, inp):
                x = self.conv1(inp)
                x = F.leaky_relu(x, 0.2)
                x = self.conv2(x)
                x = F.leaky_relu(inp + x, 0.2)
                return x

        prev_ch = in_ch
        self.convs = []
        self.upconvs = []
        layers = self.find_archi(patch_size)
        
        level_chs = { i-1:v for i,v in enumerate([ min( base_ch * (2**i), 512 ) for i in range(len(layers)+1)]) }

        self.in_conv = nn.Conv2D( in_ch, level_chs[-1], kernel_size=1, padding='VALID', use_wscale=True, dtype=conv_dtype)

        for i, (kernel_size, strides) in enumerate(layers):
            self.convs.append ( nn.Conv2D( level_chs[i-1], level_chs[i], kernel_size=kernel_size, strides=strides, padding='SAME', use_wscale=True, dtype=conv_dtype) )

            self.upconvs.insert (0, nn.Conv2DTranspose( level_chs[i]*(2 if i != len(layers)-1 else 1), level_chs[i-1], kernel_size=kernel_size, strides=strides, padding='SAME', use_wscale=True, dtype=conv_dtype) )

        self.out_conv = nn.Conv2D( level_chs[-1]*2, 1, kernel_size=1, padding='VALID', use_wscale=True, dtype=conv_dtype)

        self.center_out  =  nn.Conv2D( level_chs[len(layers)-1], 1, kernel_size=1, padding='VALID', use_wscale=True, dtype=conv_dtype)
        self.center_conv =  nn.Conv2D( level_chs[len(layers)-1], level_chs[len(layers)-1], kernel_size=1, padding='VALID', use_wscale=True, dtype=conv_dtype)


    def features(self, x, levels='auto'):
        """返回判别器中间层的特征图，供「固定判别器特征匹配」用。

        用途：把一份权重**永不更新**的判别器当感知损失（LPIPS 那套做法）。
        和直接用 logit 的区别很关键 ——
          logit 是标量，D 冻结后最优 G 会退化成常数函数（mode collapse 的极端形式）；
          特征图逐位置保留了空间结构，target 不同最优解就不同，不会坍缩。

        为什么不能只用 center_conv：它是瓶颈，输入 416、strides=[2,2,1,2,2]，
        特征图只有 13x13，空间信息几乎没了，拿它做 L2 等于只比「整体风格」。
        所以取 upconvs 上采样过程中的中间层，分辨率和通道都更合理。

        levels: 'auto' 取三层（center_conv 后 + upconvs 第 2、4 个拼接后）
                也可以传 list[int] 指定 upconv 的索引。
        返回 list[Tensor]，从低分辨率到高分辨率。
        """
        if self.use_fp16:
            x = x.to(torch.float16)
        x = F.leaky_relu(self.in_conv(x), 0.2)
        encs = []
        for conv in self.convs:
            encs.insert(0, x)
            x = F.leaky_relu(conv(x), 0.2)
        _, x = self.center_out(x), F.leaky_relu(self.center_conv(x), 0.2)
        feats = [x]
        n_up = len(self.upconvs)
        if levels == 'auto':
            want = {n_up // 2, n_up - 1}          # 中间和最后一级
        else:
            want = set(int(v) for v in levels)
        for i, (upconv, enc) in enumerate(zip(self.upconvs, encs)):
            x = F.leaky_relu(upconv(x), 0.2)
            x = torch.cat([enc, x], dim=1)
            if i in want:
                feats.append(x)
        return feats

    def forward(self, x):
        if self.use_fp16:
            x = x.to(torch.float16)
            
        x = F.leaky_relu( self.in_conv(x), 0.2 )

        encs = []
        for conv in self.convs:
            encs.insert(0, x)
            x = F.leaky_relu( conv(x), 0.2 )
            
        center_out, x = self.center_out(x), F.leaky_relu( self.center_conv(x), 0.2 )

        for i, (upconv, enc) in enumerate(zip(self.upconvs, encs)):
            x = F.leaky_relu( upconv(x), 0.2 )
            # 使用硬编码的1来避免导入问题（NCHW格式的通道轴）
            x = torch.cat( [enc, x], dim=1)

        x = self.out_conv(x)
        
        if self.use_fp16:
            center_out = center_out.to(torch.float32)
            x = x.to(torch.float32)

        return center_out, x

nn.UNetPatchDiscriminator = UNetPatchDiscriminator
