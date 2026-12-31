# StyleGAN 机制、真实工程证据与 256 微观细节增强设计

> 项目：DeepFaceLab-PyTorch 4.1（DF-UD / c-e-m 后缀体系）
> 日期：2026-12-31
> 状态：研究 + 设计方案（当前代码尚未实现 DetailROI / 新细节头；第 5 节为准现状）
> 目标：在 **256 模型直接输出微观细节、不接外部后处理、不依赖 VGG / 高斯高频加权、推理速度基本不变** 的约束下，给出一套可落地的分阶段方案。

## 目录

- [1. 一页结论](#sec1)
- [2. 问题定义：256 为什么难出微观细节](#sec2)
- [3. 行业证据：别人实际怎么做](#sec3)
- [4. StyleGAN 熟读笔记](#sec4)
- [5. 当前 DF-UD 实现现状](#sec5)
- [6. 设计方案：DF-UD 256 内部细节增强](#sec6)
- [7. 参数 / 显存 / 推理速度预算](#sec7)
- [8. 训练数据、损失与训练流程](#sec8)
- [9. A/B 实验矩阵与验收标准](#sec9)
- [10. 风险、回滚与兼容性](#sec10)
- [11. 代码位置与落地清单](#sec11)
- [12. 参考链接与证据索引](#sec12)
- [13. Lean 形式化骨架](#sec13)
- [14. Pilot 实测结论（2027-01-01）](#sec14)

<a id="sec1"></a>
## 1. 一页结论

1. **256 的微观细节问题不是 loss 权重问题。** 对齐后整脸约 200 px，眉毛/睫毛只有 0.5–1 px，属于低于/接近 Nyquist 的频段；目标图本身经过低通和压缩，像素监督本身不确定。VGG / 高斯高通 / 频域加权只能重新分配已有梯度，不能凭空产生可靠的毛发级信息。
2. **真正需要的是三件事之一：高分辨率监督、学习到的纹理先验、或者局部参考纹理。** 行业实际工程落在这三条上：高分辨率训练（HifiFace 512、SimSwap-HQ 512）、生成先验/码本（GFPGAN 的 StyleGAN2 GFP、CodeFormer 的 1024 codebook、VQFR 的 VQ 字典、DFDNet 部件字典）、局部/多尺度对抗（PSFRGAN、HifiFace 的 multi-scale D、pix2pixHD 的 MultiscaleDiscriminator）。
3. **推荐方案主线（不接外部后处理、不玩 VGG/高斯）：**
   - P0：DetailHead 升级为 **StyleGAN 式 per-layer 可学习噪声注入 + 分层 FiLM 风格调制**（推理几乎零成本，先验证微纹理/眼神高光）。
   - P1：**固定对齐 ROI（眼+眉 / 唇）2× 内部细节合成**（DetailROI，PixelShuffle 2× 后 area 下采样回 256，输出仍 256），训练时用 512/640 对齐图的 ROI 做 L1 监督。
   - P2：**训练期局部/部件判别器**（全脸小 PatchGAN + 眼唇 ROI D，R1/EMA/学习率限制），推理全部丢掉。
   - P3（可选）：推理端若可拿到 ≥512 对齐图，加一条极轻的高分辨率参考纹理支路；不强依赖。
4. **5×5 卷积不是根因。** 5×5 只出现在 Encoder 的 Downscale；Decoder/DetailHead/FusionHead/GAN D 都是 3×3/1×1。640 快出细节主要来自像素预算、Inter 容量按分辨率平方增长、GAN patch 相对脸更小、以及更高空间网格。
5. **256 分辨率下细节的真实性有物理上限。** 任何方案在 256 上练出的眉毛/高光都是基于数据分布/先验的合成，不是逐根还原；但可以做到自然、清晰、随表情/姿态变化，避免长期硬练导致的僵硬和过拟合。

<a id="sec2"></a>
## 2. 问题定义：256 为什么难出微观细节

### 2.1 像素预算与 Nyquist 极限

- 256 对齐图整脸宽度约 180–220 px；眉毛/睫毛单根宽度约 0.5–1 px，唇纹、眼神高光点也只有 1–3 px。
- 采样定理要求一个周期至少两个采样点；0.5–1 px 的特征已经落在采样极限附近或以下，会被对齐/缩放/视频压缩低通进皮肤颜色。
- 结果是：目标图的高频不是清晰但难学，而是被平均后模糊且多解；不同高清眉毛下采样到 256 可能得到几乎相同的模糊像素。

### 2.2 训练动力学：低频先收敛，高频梯度弱且嘈杂

- 重建损失（DSSIM/MSE）的主要梯度来自脸型、肤色、五官位置等低频；高频残差幅值小、梯度弱。
- 长期训练能降低像素 loss，但模型会走捷径：把训练集的眉毛/眼周纹理记成身份/样本特征，而不是学可随姿态/表情变化的通用细节。
- 过拟合后出现僵硬：换脸时高频纹理仍黏在源身份/原姿态上，眼神、眉头、嘴角不跟随 dst 目标表情变化；或 GAN 判别器过拟合导致噪点/塑料感。

### 2.3 5×5 卷积的作用与误解

当前代码核实（app/engine/core/leras/archis/DeepFakeArchi.py）：

- Encoder Downscale：5×5 stride 2 + SAME（唯一大面积用 5×5 的地方；-udt 多一级）
- Decoder Upscale：3×3 + depth_to_space；ResidualBlock：3×3；out_conv：1×1/3×3
- DetailHead：3×3（dilation 1/2/4）+ 1×1
- FusionHead / FlowHead：3×3 / 1×1
- GAN UNetPatchDiscriminator：3×3 卷积 + 1×1 输出

5×5 主要提供更大上下文感受野；如果它是细节根因，更可能表现为纹理发糊/混叠，而不是睫毛和高光更快成形。640 的优势来自：

- 像素预算 6.25×（相对 256）
- 256→640：Inter 的 lowest_dense_res=resolution//32 从 8→20，dense1/dense2 参数量按 resolution² 增长
- GAN 固定像素 patch（如 16/32）在 640 上覆盖脸的比例小得多，更专注局部毛发/高光
- Decoder / DetailHead / FusionHead 在全分辨率附近工作的空间单元格更多

### 2.4 维度排序经验（针对细节重建）

经验排序：**分辨率 >> d_dims > ae_dims >> e_dims**

- 分辨率：细节上限与空间自由度
- d_dims：Decoder 主宽度，同时决定 DetailHead/FusionHead 的 feat_ch = d_dims*2
- ae_dims：身份/颜色/姿态等低频信息容量，对局部像素细节边际收益较低
- e_dims：编码器特征提取能力，64 左右通常够；对最终睫毛/高光不是主瓶颈

<a id="sec3"></a>
## 3. 行业证据：别人实际怎么做

以下均为实际仓库/代码/论文摘要核对结果（2026-12-31 检查）。

| 方向 | 实际工程 / 论文 | 核对事实 | 对 256 细节的启示 | 局限 |
|---|---|---|---|---|
| GAN 生成先验 | GFPGAN (CVPR 2021) [repo](https://github.com/TencentARC/GFPGAN) | gfpgan/archs/gfpganv1_clean_arch.py：StyleGAN2GeneratorCSFT 继承 StyleGAN2GeneratorClean，支持 randomize_noise；论文提出 Generative Facial Prior (GFP) + CS-SFT | 细节可由预训练高分辨率人脸 GAN 先验补出 | 属于独立修复模型/外部后处理；身份保真有限 |
| GAN 先验 bank | GLEAN (arXiv 2207.14812) [paper](https://arxiv.org/abs/2207.14812) | 摘要：用 pretrained GAN (StyleGAN/BigGAN) 作为 Generative Latent Bank，单次 forward 不需要 per-image inversion | 强先验能在小输入下生成高频 | 外部超分/修复模型；依赖预训练权重大 |
| 生成空间优化 | PULSE [repo](https://github.com/adamian98/pulse) | README：给定低分辨率图，在 StyleGAN 生成空间搜索高分辨率且下采样一致的人脸 | 低清输入也能通过 latent search 得到高分辨率真实感 | 推理需优化循环，慢；不保身份细节 |
| 每层噪声 | StyleGAN2-ADA [repo](https://github.com/NVlabs/stylegan2-ada-pytorch) | training/networks.py：每层 register_buffer noise_const，noise_strength = Parameter(zeros())；noise_mode random/const/none | 微纹理（毛孔/发丝/高光）由可学习噪声注入生成 | 需要 GAN 联合训练；随机噪声可能闪烁，推理用 const |
| 码本先验 | CodeFormer (NeurIPS 2022) [repo](https://github.com/sczhou/CodeFormer) | basicsr/archs/codeformer_arch.py：CodeFormer(VQAutoEncoder)，codebook_size=1024，latent_size=256，VQAutoEncoder(512,...)；Transformer 预测码字索引；输出 512 | 离散 codebook 字典提供视觉原子，降低低清映射歧义 | 512 修复模型，属于外部后处理 |
| VQ 字典 | VQFR (ECCV 2022 Oral) [repo](https://github.com/TencentARC/VQFR) | README/论文：研究 Vector-Quantized (VQ) dictionary 用于盲脸修复，并行 decoder 平衡纹理/保真 | 纹理来自字典先验，而非单像素回归 | 外部修复模型 |
| 部件字典 | DFDNet (ECCV 2020) [paper](https://arxiv.org/abs/2008.00418) | 摘要：对左/右眼、鼻子、嘴巴用 K-means 构建 deep dictionaries，匹配并用 DFT 块转移高质量细节 | 五官分部件建字典/先验，对眉毛、眼睛、嘴唇最有效 | 需要高质量字典构建；外部修复 |
| 解析 + 多尺度 | PSFRGAN (CVPR 2021) [repo](https://github.com/chaofengc/PSFRGAN) | models/networks.py：parsing_ch=19，MultiScaleDiscriminator + NLayerDiscriminator；README 使用 512 parsing masks；论文为 progressive semantic-aware style transformation | 语义 parsing + 多尺度 D + 渐进式恢复对局部部件有效 | 需要 parsing 模型；外部增强 |
| 语义区域归一化 | SEAN (CVPR 2020) [repo](https://github.com/ZPdesu/SEAN) | README/论文：Semantic Region-Adaptive Normalization，按 segmentation mask 分区调制 | 给眼/唇不同区域不同 gamma/beta，比全图共享更强 | 图像合成，不是换脸；需要 parsing |
| 高分辨率 + 多尺度 D | HifiFace [repo](https://github.com/maum-ai/hififace) | README：论文有 256/512 两版；512 需额外数据预处理；实现使用来自 SPADE 的 multi-scale discriminator；训练需要 PSFRGAN parsing maps | 高分辨率 + 多尺度 D + parsing 是成熟组合；512 需单独数据准备 | 512 训练/显存代价大 |
| 高分辨率换脸 | SimSwap-HQ [repo](https://github.com/neuralchen/SimSwap) | README：用 VGGFace2-HQ 512×512 训练 512 模型；替换 patch discriminator 为 projected discriminator | 高分辨率目标数据是清晰细节的基础 | 需要 512 HQ 数据集 |
| Diffusion 先验 | DiffSwap (CVPR 2023) [repo](https://github.com/wl-zhao/DiffSwap) | README：基于 Stable Diffusion 的 3D-aware masked diffusion 换脸 | 扩散先验可直接生成高频细节，换脸可控 | 推理比单 GAN 重很多 |
| 局部 ROI SR | LocalSR (arXiv 2412.04314) [paper](https://arxiv.org/abs/2412.04314) | 摘要：只对指定 ROI 做超分，同时用全图上下文；base / global context / proximity 三模块 | 支持只在 ROI 上做高分辨率计算的思路，和 DetailROI 最接近 | 通用图像局部 SR，不是换脸模型 |
| 多尺度判别器 | pix2pixHD [repo](https://github.com/NVIDIA/pix2pixHD) | models/networks.py：MultiscaleDiscriminator 默认 num_D=3，循环创建 NLayerDiscriminator | 全局 D + 局部/多尺度 D 的成熟范式 | 无 parsing/部件针对性 |
| 反面修正 | Smooth-Swap (CVPR 2022) [paper](https://arxiv.org/abs/2112.05907) | 摘要：generic U-Net generator + 三个基础 loss + supervised contrastive identity embedding | 不是 StyleGAN 架构，不能拿来证明 StyleGAN prior | 之前把它归到 StyleGAN 系是错误，已在本文修正 |

补充事实：低分辨率换脸工程通常会在换脸后接一个外部修复/增强模型（GFPGAN/CodeFormer 等），因为单靠 128/256 swapper 本身很难兼顾身份和高频细节。用户要求不外挂，等价于把这些机制（codebook / prior / 部件字典 / ROI SR）内部化到模型里，成本和风险更高，但方向有上述真实工作支撑。

<a id="sec4"></a>
## 4. StyleGAN 熟读笔记

### 4.1 为什么它影响这么大

StyleGAN 不是发明了全部 GAN 理论，而是把高分辨率人脸生成真正有效的结构母题整合成标准范式：

- 解耦隐空间（Mapping Network → W）
- 逐层风格调制（Style Modulation / AdaIN / weight demodulation）
- 常数输入（constant 4×4）而不是直接输入噪声
- 每层独立噪声注入（stochastic variation）
- coarse-to-fine 分层生成（浅层姿态/结构，深层颜色/纹理）
- 稳定训练配方（R1、path length、lazy regularization、ADA）

后来 GFPGAN / GLEAN / PULSE / 各类 inversion/editing 都围绕这些积木展开，所以会感觉 StyleGAN 贡献了 99% 的理论。

### 4.2 关键机制（StyleGAN1 → StyleGAN2 → ADA → StyleGAN3）

1. **Mapping Network / W 空间**
   - z 经 8 层 MLP 映射到 W，而不是直接进生成器。
   - W 更平滑、解耦，支持 truncation trick、style mixing、GAN inversion、latent editing。
   - Truncation：w = w_avg + ψ (w - w_avg)，ψ 小保真、ψ 大多样性高。

2. **常数输入 + 逐层 Style Modulation**
   - 生成器从固定可学习 4×4 常数特征开始。
   - 每层使用 w 的线性投影生成 channel-wise scale / shift（AdaIN 风格）。
   - StyleGAN2 用 weight demodulation 替代 AdaIN，减少 droplet 伪影并稳定高分辨率训练。

3. **Per-layer Noise Injection（微纹理核心）**
   StyleGAN2-ADA training/networks.py 实际代码要点：

       self.register_buffer('noise_const', torch.randn([resolution, resolution]))
       self.noise_strength = torch.nn.Parameter(torch.zeros([]))
       ...
       if self.use_noise and noise_mode == 'random':
           noise = torch.randn([batch, 1, resolution, resolution]) * self.noise_strength
       if self.use_noise and noise_mode == 'const':
           noise = self.noise_const * self.noise_strength

   - 每层独立、noise_strength 零初始化（起点无噪声，训练决定幅度）。
   - 训练 random 提供随机变化，推理 const 提供确定性纹理、避免视频闪烁。
   - 皮肤毛孔、发丝、唇纹、眼神高光等 stochastic variation 因此不靠像素回归，而靠生成器卷积+噪声先验长出来。

4. **Coarse-to-fine 分层与高分辨率合成**
   - 分辨率逐层上采样 4→8→…→1024；高分辨率层使用较少通道但保留 3×3 残差/跳连。
   - StyleGAN2 取消 progressive growing，改 residual blocks + FIR 上/下采样滤波，减少棋盘格/混叠。
   - 浅层控制姿态/脸型，中层控制五官/发型，深层控制颜色/局部纹理。

5. **训练正则**
   - R1 gradient penalty：对判别器输入梯度惩罚，稳定 GAN。
   - Path Length Regularization：约束 W→图像的 Jacobian 平滑，隐空间插值更稳定。
   - Lazy regularization：正则不必每步算，省算力。
   - Style mixing regularization：两个 z 分层混合，迫使不同层解耦不同尺度风格。
   - StyleGAN2-ADA：有限数据下自适应判别器增强（ADA），防止 D 过拟合——对应小数据/低分辨率长期训练过拟合问题。

6. **StyleGAN3 alias-free**
   - FIR 滤波替换 naive 上/下采样，处理连续信号，平移/旋转等变，减少纹理闪烁。
   - 对视频换脸/动画更友好，但结构更复杂，当前 DF-UD 不必整套照搬。

### 4.3 StyleGAN 不能解决什么

- 它是人脸分布先验，不是源身份/源图忠实重建器；256 缺少的高频仍然只能合成（plausible hallucination），不是真实逐根眉毛。
- 换脸需要身份/姿态/表情可控；纯 StyleGAN 生成或 inversion 会有身份漂移、重建-编辑权衡。
- DiffSwap 等扩散模型在高分辨率通用生成上更强；StyleGAN 的强项在结构解耦、风格/噪声注入、面部先验与 inversion。

<a id="sec5"></a>
## 5. 当前 DF-UD 实现现状

### 5.1 后缀体系

- c = color：SkipFusion color 配色跳跃（skip_src / skip_dst，各 5,392 参数）
- e = edge：DetailHead + FusionHead（后处理 / 流动融合）
- m = mask：共享 MaskUNet（6ch = 原图 RGB + decoder RGB pred_pre；4 级 U-Net，379,553 参数；src/dst/swap 共用）
- 组合：df-ud-cem / emc 等（顺序不限）；当前发布 tag 对应 4.1-1230-b0（后续已拉取远程 4.1-beta 的 resize/preview 与 HSV 渐变提交）

### 5.2 DetailHead 当前实现（约 124,331 参数）

代码：app/engine/core/leras/archis/DeepFakeArchi.py（DetailHead 约 727–840 行）

- C = 48；K_MAT = 8
- 输入：img(3) + cond_img(3) + mask(1) + CoordConv x/y(2) + decoder feat 投影(16) = 25ch
- 卷积：c1 25→48；c2/c5 48→48 3×3；c3 dilation 2；c4 dilation 4；c6 48→24；c7 24→3
- 全局材质：mat(1→64*8) + sel(48→8) + gproj(48→64) + film1(64→64) + film2(64→96)
  - K=8 材质码本 softmax 选择后混合 + gproj 全局上下文
  - FiLM gamma/beta 用 0.5*tanh 限幅
- 纹理种子：8 对 sin/cos 频率（16ch）→ tex_proj(16→48)，0.1 缩放
- 零初始化：c7、film2、tex_proj（起点恒等）
- 残差：0.15 * tanh(d / 0.15)，输出 clamp(img + d, 0, 1)
- mask 门控在 Model_pytorch._detail 中按 masked_training 做：out = img + (out-img)*mask

局限：

- 所有调制都是全图一个全局材质码（per-image），没有 per-layer / per-region 风格调制
- 没有可学习的随机噪声注入，只有手工 sin/cos 坐标基
- 48ch/256 全图容量有限，无局部 2× 细节合成
- 对 256 的模糊目标，长期训练容易过拟合纹理

### 5.3 其他相关模块

- FusionHead（约 842–942 行）：1/8 FlowHead 预测 flow_px = 24*tanh；grid_sample 对齐 input；固定 m；combine_mask 时 m_out = m * inmask_aligned；fused = m_out*pred + (1-m_out)*input_aligned。
- MaskUNet：in_ch=6、base_ch=16，enc0 6→16 @256 → Downscale 32@128 → 64@64 → 64@32 → ResBlock → up3 64@64 → up2 32@128 → up1 16@256 → 1×1 → sigmoid。
- 当前完整模型约 131.61M 参数（含旧 decoder mask 分支保留但 m 后缀跳过执行；共享 MaskUNet 379,553）。
- 推理量级（RTX 5070 Laptop，bf16，batch1，256²）：完整换脸前向约 20 ms/帧级；共享 MaskUNet 单次约 2 ms；旧 decoder mask 分支被跳过。

<a id="sec6"></a>
## 6. 设计方案：DF-UD 256 内部细节增强

### 6.1 约束与设计原则

硬约束：

1. 输出分辨率保持 256（推理端不接外部 GFPGAN/CodeFormer/扩散）
2. 不用 VGG / LPIPS / 高斯高通 / 频域手工加权作为主要细节来源
3. 推理速度基本保持（目标总推理增量 ≤ 1–2 ms/帧，即约 5–10% 以内；分阶段测量）
4. 不改变已有 -ce/-emc 权重兼容性；新能力用新后缀或默认关闭选项

设计原则：

- **高分辨率监督**：训练时从 ≥512 对齐图裁 ROI 目标，直接 L1/Charbonnier 监督 2× 内部合成。
- **StyleGAN 式先验**：DetailHead/DetailROI 加 per-layer learnable noise + 分层 FiLM 调制。
- **区域聚焦**：利用 DFL 对齐模板的固定 ROI（眼+眉、嘴唇）与 mask 条件，不引入外部 parsing 模型；可选轻量 parsing。
- **训练期局部判别器**：只在训练加多尺度/ROI D，推理丢弃；不依赖 VGG。
- **可回滚、可 A/B**：新后缀 -r（暂定名，ROI detail）承载新权重，不污染旧 -e。

### 6.2 总体结构（ASCII 流程）

    pred_pre (decoder RGB, 256)
      ├─ 全脸 DetailHead v2：StyleNoise + 多层 FiLM + 现有 mask/coord/feat
      │     → detail_full (256)
      └─ ROI 裁片：左眼+眉、右眼+眉、嘴唇（固定对齐模板 / mask soft ROI）
            → DetailROI（共享，2× 内部合成）
            → PixelShuffle ×2 → 128×128 细节残差
            → area 下采样回 ROI 尺寸 → soft ROI 权重 + mask 融合
      → FusionHead（保持现有 flow / mask 合成）
      → 256 输出

不改变主干 Encoder/Inter/Decoder；MaskUNet 独立不变；推理仍输出 256。

### 6.3 阶段 P0：DetailHead v2（StyleNoise + 分层 FiLM）

#### 6.3.1 Per-layer Noise Injection

在 c2 / c3 / c4 / c5 / c6 的特征后加入每层可学习噪声：

    每层 b：
      noise_strength_b = Parameter(zeros())       # 标量，初始化 0 → 起点恒等
      训练：noise ~ N(0,1) [B,1,H,W] * noise_strength_b
      推理：noise = const_noise_b * noise_strength_b（确定性，防视频闪烁）
      x = x + noise * region_noise_scale(mask/ROI)  # 可选区域缩放

实现要点：

- const_noise 不存大权重：用层序号/固定伪随机生成 2D 高斯表，或保存为 buffer（注意 Saveable 的 pth 兼容；优先程序化生成避免新增大文件）。
- noise_strength 存进现有 pth 参数列表即可；旧权重缺失时初始化为 0（严格恒等起点）。
- 噪声幅值用 max clamp 或 tanh 限制，避免训练早期爆纹理。
- 推理固定噪声 seed；同一模型不同帧不随机变化，保持视频稳定。

参数量：每层 1 个标量，可忽略；推理成本为逐元素 add/mul，< 0.1 ms。

#### 6.3.2 分层 FiLM 风格调制（替代/增强当前单一 film2）

当前只有一个全图全局 FiLM。改为多个阶段：

- 上下文来源：decoder feat 的全局池化（或 inter code 的池化）+ 当前特征 x 的全局池化 + mask 覆盖率/局部 ROI 统计
- 每阶段独立线性层输出 gamma, beta（通道 C=48）：
  - stage1 (c2/c3)：低层结构/轮廓风格，gamma/beta
  - stage2 (c4/c5)：中频纹理/皮肤，gamma/beta
  - stage3 (c6)：细纹理/高光，gamma/beta
- 保持 0.5*tanh 限幅，film 初始化为零（起点恒等）
- 保留 K_MAT 材质码本作为全局先验输入（材质码→阶段风格）

新增参数估算：每阶段 64→96 线性 ~6k；3 阶段约 15–25k（可忽略）。推理成本 < 0.1 ms。

### 6.4 阶段 P1：区域条件调制（固定对齐 ROI / 可选 parsing）

- 利用 DFL 对齐人脸模板的固定相对坐标（无需外部 landmark 模型）定义 ROI：
  - 左眼+眉：x 0.18–0.46, y 0.28–0.46
  - 右眼+眉：x 0.54–0.82, y 0.28–0.46
  - 嘴唇：x 0.32–0.68, y 0.58–0.78
  - 坐标可按实际 face_type / resolution 微调；用 soft mask 避免硬边拼缝
- 为每个 ROI 生成 soft weight（或一个 4ch 的 ROI 编码图），输入风格/噪声调制：
  - 眼周区域允许更高频噪声强度与更强的 c6 细节 gamma
  - 嘴唇类似；皮肤区降低噪声，避免整脸起噪
- 可选：轻量 parsing head（眼/眉/唇/皮肤 5–8 类）在训练数据有 parsing 或自动生成时使用；初始不做，固定 ROI 先跑通。

### 6.5 阶段 P2：DetailROI 内部 2× 细节合成（核心）

#### 6.5.1 模块结构

共享一个 DetailROI（所有 ROI 共用权重，避免参数膨胀）：

输入 ROI（从 256 图裁 64×64 左右，嘴唇可用 64×40）：
- 当前 256 RGB crop（或 pred_pre）
- mask crop（1ch）
- CoordConv（2ch）
- decoder feat crop 经 1×1 投影到 16ch（可选）

结构（示例，可调）：

    Conv 3×3: (3+1+2+16=22) → 32
    ResidualBlock 3×3 ×2（depthwise-separable 或普通 3×3，32ch）
    Conv 3×3 32→32
    PixelShuffle ×2：32→ (12ch at 2×) → Conv 3×3 12→3 残差（tanh 限幅 ±0.15）
    或：Conv 32→12 → PixelShuffle(2) → Conv 3×3 12→3
    → area/bilinear 下采样回 ROI 尺寸，乘 soft ROI weight × mask
    → 加回 256 图

推理：输出仍 256；2× 只在 3 个小 ROI 上做，不做整脸 512。

#### 6.5.2 为什么这样能出 256 小细节

- 模型内部用 128×128 网格合成睫毛/唇纹/高光，再通过 area/learnable 下采样压回 256 → 256 的 1px 特征得到更干净的抗锯齿对比
- 细节来自训练时 512/640 的 ROI 目标 L1 监督，而不是对 256 模糊残差做锐化
- 共享 ROI 头容量集中在眉眼/嘴唇，避免全图 256 卷积堆通道导致的性能问题
- 与 P0 的噪声/FiLM 组合：2× 网格 + 噪声产生自然毛丝/高光，FiLM 控制区域/身份风格

#### 6.5.3 参数量/速度估算

- DetailROI 约 100–200k 参数（32ch depthwise-separable + 1×1；3 个 64×64 ROI）
- 推理增量约 0.5–1.5 ms（取决于 ROI 数量和卷积实现；需实测）
- 显存增量很小（ROI 小特征图），不影响主模型 batch

### 6.6 阶段 P3：训练期局部判别器 / 部件 D（推理零成本）

- 全脸 D：保留现有 UNetPatchDiscriminator / PatchGAN，但 256 下按相对脸大小调小 patch（如 patch_size 8/16），避免 D 只看整脸结构
- ROI 部件 D（训练时）：
  - 眼+眉 ROI D、嘴唇 ROI D（可在 2× ROI 上判别，或裁剪后上采样到 128）
  - 小 conv 3×3 堆叠、限制感受野；输出 patch 真假
  - R1 / lazy reg / 判别器 EMA / lr 限制 / 早停，防噪声
- 特征匹配：可选使用判别器中间特征做 feature matching（不是 VGG）
- 权重调度：ROI L1 为主，GAN/D 权重小（例如局部 D 初始 0.02–0.1 量级按实际调）
- 推理时删除 D；对速度零影响

### 6.7 阶段 P4（可选）：512 参考纹理支路（如果推理能拿到高分辨率对齐输入）

- 对齐器同时输出 ≥512 对齐 crop；只对眼/眉/唇 ROI 过小型 depthwise 编码器，提取真实高频
- 通过小 FiLM/flow 调制注入 DetailROI；模型内部完成，不是外部后处理
- 真实睫毛/高光更忠实；代价是推理多一次小 ROI 编码（估计 +0.5–1ms）
- 如果约束是严格只有 256 输入，则跳过 P4，依赖 P0–P3 的生成先验/高清监督

### 6.8 后缀与兼容性设计

推荐新增实验后缀字符 **r**（ROI detail / detail v2），例如 df-ud-er 或 df-udt-emcr：

- 不修改现有 -e 的 DetailHead 权重布局（旧 pth 继续可用）
- 新后缀模型才实例化 DetailROI / StyleNoise 参数；旧 -e 模型行为不变
- 需要同步扩展：
  - app/engine/core/archi_names.py（ARCHI_FEATURE_CHARS / 组合解析）
  - app/engine/core/leras/archis/archi_parse.py
  - Model_pytorch 参数构建 / 优化器 / 冻结 / 预览
  - 新建模型面板 / UI 后缀选项 / 模型结构展示
- 如果不加新字符，也可先用独立开关 options（需评估与现有 UI/参数页的一致性）；推荐新后缀更符合当前 c/e/m 设计哲学。

<a id="sec7"></a>
## 7. 参数 / 显存 / 推理速度预算

| 组件 | 当前 | 方案增量估计 | 推理增量 |
|---|---:|---:|---:|
| DetailHead | 124,331 | P0噪声/多阶段FiLM：约 +15–30k | <0.1 ms |
| DetailROI | 0 | 约 100–200k | 约 0.5–1.5 ms |
| ROI embedding / masks | 0 | 可忽略（固定模板） | 约 0.05 ms |
| 部件判别器 | 0 | 训练期几十万参数（推理丢弃） | 0 |
| 参考纹理支路（可选） | 0 | 约 50–150k | 约 0.5–1 ms |
| 现有共享 MaskUNet | 379,553 | 不变 | 约 2 ms（实测量级） |

- 目标总推理增量：≤ 1–2 ms/帧（相对当前约 20 ms 级，约 5–10%）；先做 P0，再逐项实测。
- 显存：DetailROI 只在 ROI 小图上工作，显存影响很小；训练额外高分辨率 crop 和 D 会增加训练显存，需按机器调整 batch。
- 所有速度数据必须在目标 GPU 上实测（之前测量环境为 RTX 5070 Laptop；训练占用 GPU 时会变慢）。

<a id="sec8"></a>
## 8. 训练数据、损失与训练流程

### 8.1 数据要求

- 为 ROI 2× 监督，需要 ≥512（最好 640）对齐人脸数据：
  - 从原视频/原图重新提取 aligned faces，而不是把已有 256 放大
  - 256 分支作为主模型输入/目标；512/640 分支只用于裁 ROI 目标
  - 同一 identity/帧的 train/val 分离，防止同人泄漏
- 对齐模板一致：256 与 512 的 ROI 相对坐标一致；ROI 目标从高分辨率 aligned 图裁剪并缩放
- 可选：已有 parsing masks 可用于区域 mask / 区域 D；没有则用固定 ROI + 模型 mask

### 8.2 损失

| 损失 | 作用 | 备注 |
|---|---|---|
| 主重建 DSSIM+MSE（masked） | 结构与遮罩内重建 | 保持现有 |
| DetailHF 全频 L1（现有 detail_hf_power） | 全脸细节 | 保持，但不再作为唯一细节来源 |
| ROI 2× L1 / Charbonnier | DetailROI 核心监督 | 目标来自 512/640 ROI；权重 0.5–1.0 起调 |
| ROI / 全脸局部 GAN（训练期 D） | 微纹理分布、睫毛/高光锐度 | R1/lazy/EMA/lr cap；权重小起步 |
| 可选 D feature matching | 局部特征一致性 | 不使用 VGG |
| 可选 reference 纹理监督 | P4 支路 | 仅在高分辨率输入可用时 |

不使用：VGG perceptual、高斯高通加权、手工频域损失作为主细节监督。

### 8.3 训练流程建议

1. 先加载已有 256 模型（如 df-ud-ce / emc）冻结主干或小 lr，先训 P0（noise/FiLM）观察是否改善高光/皮肤
2. 加入 P1 固定 ROI 调制，确认不产生区域拼缝
3. 引入 DetailROI + 512 ROI L1（先只 L1，不加 D），对比局部眼/唇 crop
4. 加全脸小 PatchGAN / ROI 部件 D（小权重、R1、EMA），观察是否出现噪点/僵硬
5. 用 holdout 人品/表情/视频时序评估，必要时早停
6. 每一步保存权重和配置，支持回滚到 -ce/-emc 原模型

<a id="sec9"></a>
## 9. A/B 实验矩阵与验收标准

| 实验 | 配置 | 目的 |
|---|---|---|
| E0 | 当前 df-ud-ce / emc 256 | 基线 |
| E1 | +DetailHead StyleNoise | 验证可学习噪声是否改善皮肤/高光/睫毛，是否增加闪烁 |
| E2 | +多层 FiLM 风格调制 | 验证 coarse-to-fine 调制对眼神/唇部的影响 |
| E3 | +固定 ROI 区域调制 | 验证局部区域收益与拼缝风险 |
| E4 | +DetailROI + 512 ROI L1（无 D） | 验证核心 ROI 2× 内部合成的真实收益 |
| E5 | +训练期 ROI/全脸局部 D | 验证对抗对微纹理/锐度的提升与过拟合风险 |
| E6 | +可选 512 参考支路 | 验证参考真实纹理的保真提升与速度代价 |

评估指标（不使用 VGG perceptual 作为主指标）：

- 视觉：眼+眉、嘴唇、眼神高光局部放大对比；跨表情/跨姿态/跨身份 holdout
- 分布：FID / KID（Inception 特征，不依赖 VGG）用于整体分布变化
- 时序：视频换脸相邻帧一致性、闪烁（光流/差分统计）
- 身份/结构：ArcFace 相似度（身份保持）、mask IoU（遮罩）
- 性能：目标 GPU 上 ms/帧、FPS、显存峰值（必须与 E0 同条件对比）

验收建议：局部主观 A/B 明显改善 + holdout 不出现僵硬/噪点 + 推理增量 ≤ 1–2ms 才保留该改动。

<a id="sec10"></a>
## 10. 风险、回滚与兼容性

- 噪声注入可能造成视频闪烁 → 推理固定 const noise，训练时也限制 noise 幅度；必要时对 noise 做区域 mask
- 部件 D 过强 → 输出噪点/僵硬；限制 D lr、使用 R1/EMA、早停；D 权重作为调参重点
- ROI 拼缝 → soft ROI weight + mask 过渡；在 2× 下采样回写时做 Gaussian/area 抗锯齿（注意不是把 Gaussian 当高频 loss，只是融合窗）
- 高分辨率数据对齐不一致 → 重新提取 aligned 512/640，ROI 坐标/裁剪需严格对应 256 模板
- 权重兼容 → 新后缀/新模块独立 pth；旧 -ce/-emc 不改变布局；加载缺失参数时零初始化保证恒等起点
- 性能回退 → 每阶段实测；如果 DetailROI 超预算，优先减少 ROI 数量/卷积宽度或只保眼+唇
- 不要长期在 256 死磕 → 如果 256 目标已明显受限，应直接考虑 640 模型或外部先验（但本方案优先在现有约束内最大化）

<a id="sec11"></a>
## 11. 代码位置与落地清单

当前关键文件（行号会随提交变化，以搜索符号为准）：

- app/engine/core/leras/archis/DeepFakeArchi.py
  - Encoder：约 395–472
  - Decoder：约 515–664
  - SkipFusion：约 665–725
  - DetailHead：约 727–840
  - FusionHead：约 842–942
  - MaskUNet：约 944–1010
- app/engine/models/Model_SAEHD/Model_pytorch.py
  - suffix 标志（skip_mode / detail_enhance / mask_unet_enabled）
  - DetailHead/FusionHead/MaskUNet 构建（约 1520–1555）
  - optimizer aux 参数（约 1761–1807）
  - 冻结块（约 2100–2250）
  - _detail / _detail_delta（约 863–1053）
  - 前向 / AE_merge / 预览（_forward_df/_forward_liae/AE_view/AE_merge）
- app/engine/core/archi_names.py / archi_parse.py：后缀解析
- app/web/js/app/25-train-cfg.js：参数页 / 冻结行过滤
- app/web/js/app/40-train-extra.js：新建模型面板
- app/server/_common/model_info.py：结构展示
- docs/diagrams/：现有 DF-UD-EMC 架构图（蓝图 + 深色版）

落地顺序：

1. 设计/实现 P0：DetailHead 加 noise_strength + 多阶段 FiLM（新后缀，默认关闭/独立测试）
2. 数据准备：512/640 aligned faces + ROI 裁剪脚本 + train/val 划分
3. P1/P2：DetailROI 模块 + forward/AE_merge/预览接线 + ROI L1 损失
4. 训练期 D：全脸小 PatchGAN / ROI 部件 D + R1/EMA
5. 基准：同 GPU、同数据、同 seed，跑 E0–E5；记录速度/参数/画质
6. 若验证有效再接入 WebUI 选项/后缀、更新本文档和 DETAIL_EXPERIMENTS.md

<a id="sec12"></a>
## 12. 参考链接与证据索引

### 已核对的真实代码/论文

- StyleGAN2-ADA 官方代码（每层 noise_strength/random/const）：https://github.com/NVlabs/stylegan2-ada-pytorch
- StyleGAN2 论文：https://arxiv.org/abs/1912.04958
- StyleGAN3 alias-free：https://arxiv.org/abs/2106.12423
- GFPGAN（StyleGAN2GeneratorCSFT / Generative Facial Prior）：https://github.com/TencentARC/GFPGAN
- GLEAN（Generative Latent Bank；摘要确认用 pretrained StyleGAN/BigGAN）：https://arxiv.org/abs/2207.14812
- PULSE（StyleGAN 生成空间搜索）：https://github.com/adamian98/pulse
- CodeFormer（codebook_size=1024 / 512 输出 / VQAutoEncoder）：https://github.com/sczhou/CodeFormer
- VQFR（VQ dictionary）：https://github.com/TencentARC/VQFR
- DFDNet（左右眼/鼻/嘴部件字典）：https://arxiv.org/abs/2008.00418
- PSFRGAN（parsing_ch=19 / MultiScaleDiscriminator / 512 parsing）：https://github.com/chaofengc/PSFRGAN
- SEAN（Semantic Region-Adaptive Normalization）：https://github.com/ZPdesu/SEAN
- HifiFace（256/512 模型；multi-scale discriminator from SPADE；parsing maps）：https://github.com/maum-ai/hififace
- SimSwap-HQ（VGGFace2-HQ 512×512 训练）：https://github.com/neuralchen/SimSwap
- DiffSwap（Stable Diffusion / 3D-aware masked diffusion）：https://github.com/wl-zhao/DiffSwap
- LocalSR（只对 ROI 局部超分 + 全局上下文）：https://arxiv.org/abs/2412.04314
- pix2pixHD（MultiscaleDiscriminator，num_D=3，NLayerDiscriminator）：https://github.com/NVIDIA/pix2pixHD
- Smooth-Swap（论文摘要确认为 generic U-Net + 3 losses + contrastive identity，不是 StyleGAN）：https://arxiv.org/abs/2112.05907

### 已验证 vs 本文的设计创新

- **已验证**：StyleGAN 噪声注入机制/可学习 noise_strength；GFPGAN/GLEAN/PULSE 的生成先验；CodeFormer/VQFR 的 codebook 字典；DFDNet 部件字典；PSFRGAN/HifiFace 的 parsing + 多尺度 D；LocalSR 的 ROI 局部超分；pix2pixHD 多尺度 D；高分辨率训练（HifiFace 512 / SimSwap 512）。
- **本文提出的组合（尚无完全等价开源实现）**：在 DF-UD 256 模型内部同时落地“固定对齐 ROI 的 2× PixelShuffle 内部合成 + 512 ROI 目标 L1 + StyleGAN 式噪声/分层 FiLM + 训练期部件判别器”，且不外挂后处理、保持推理速度。需要按第 9 节做 A/B 验证后再决定保留哪些部分。

<a id="sec13"></a>
## 13. Lean 形式化骨架

见 [app/docs/lean/README.md](lean/README.md) 与 [app/docs/lean/MicroDetail.lean](lean/MicroDetail.lean)。

已在 Lean 4.15.0 + Mathlib v4.15.0 下实际编译通过（lake env lean MicroDetail.lean 退出码 0，无 sorry）。

已形式化并证明的是数学骨架：

- 下采样算子存在非平凡核：两个不同高分辨率输入得到同一个低分辨率观测；零和高频扰动不改变观测（混叠/多解）。
- 同一观测下的两假设贝叶斯风险下界：平均平方误差 ≥ (h0-h1)^2 / 4，任何估计器无法突破。
- 有限 2× upsample / pair-sum downsample 玩具模型：归一化 pair-average 是 upsample 的左逆；两个不同高对比棋盘格图案在 pair-sum 后完全相同。

未（也无法作为普遍定理）形式化：DetailROI + StyleNoise + 分层 FiLM + 部件判别器在真实数据上的画质收益、非凸训练收敛/泛化、主观观感、实际毫秒级延迟。这些属于第 9 节的经验验证范围。


<a id="sec14"></a>
## 14. Pilot 实测结论（2027-01-01）

实测报告见 [DETAIL_ROI_PILOT.md](DETAIL_ROI_PILOT.md)。使用 workspace/haixiu7 与 workspace/data_dst/aligned 的 512 对齐人脸，以及 branch D 真实 pred_pre 输出做了四组 pilot：

- 2x ROI 内部合成 + 512 L1：合成/真实数据上 val L1 均未优于直接 64→64，sharpness 反而更低；
- 训练期 512 辅助头（推理不增加成本）：对 64 输出 L1/sharpness 几乎无影响；
- StyleNoise/FiLM：真实 pred_pre 上 L1 相对 Base64 降低约 0.5%，但 sharpness 仍低于 Base64；
- 强局部 PatchGAN（hinge+R1+spectral norm）在 64×64 crop 上 D 分离很慢，未见明显画质提升；
- ROI2x/Style 版 3 ROI 速度约 4–8 ms/脸，超过 +1–2 ms 预算。

因此当前版本不把 ROI2x/StyleNoise/FiLM 接入 DF-UD 主线；后续方向改为直接 64 网格的轻量细节头 + 全脸/大 patch GAN（或复用 branch D 的坐标纹理种子配方），不再把 2x 高分辨率 L1 当成主信号。

补充容量对照（Wide48，48ch/4 resblock，10k step）：L1 降到 0.0566–0.0568，PSNR 22.75–22.79，但 sharpness 仍为 0.0509–0.0511（目标 0.0679），说明纯 L1 容量不解决观感细节。