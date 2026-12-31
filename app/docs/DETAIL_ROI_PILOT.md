# DETAIL ROI 微观细节 Pilot 测试报告

> 测试时间：2026-12-31 / 2027-01-01
> 数据：src = workspace/haixiu7（8816 张 512×512 对齐人脸），dst = workspace/data_dst/aligned（34858 张 512×512）
> 环境：RTX 5070 Laptop 8GB，PyTorch CUDA，fp32（pilot 小模型）
> 代码：app/tools/detail_roi_pilot/
> 输出：workspace/experiments/roi_detail/、workspace/experiments/real_roi_detail/

## 1. 测试目的

验证 STYLEGAN_AND_DETAIL_DESIGN.md 里的最小假设：

- 256 输出下，先用 2x 内部合成（ROI 64→128，PixelShuffle×2）再 area 下采样回 256 网格，
  配合 512 高分辨率 ROI 目标（L1）是否能比直接 64→64 残差更好；
- StyleGAN 式可学习噪声（noise_strength 初始 0）+ 分层 FiLM 是否带来额外收益；
- 512 高分辨率目标仅作为**训练期辅助分支**（推理不增加计算）是否能帮助 256 输出；
- 真实 DF-UD decoder pre-detail 输出作为输入的难度是否不同；
- 额外推理耗时是否在可接受范围。

## 2. Pilot A：合成退化（512 目标裁 ROI）

数据：从 src/dst 随机抽 4000 张人脸（2000+2000），3 个 ROI（左眼+眉、右眼+眉、嘴），
共 12000 训练 crop / 720 验证 crop。ROI 128×128（512 尺度），target64 为 area 下采样，
input64 为 target64 先 area 下采样到 32 再 bilinear 上采样到 64（模拟 decoder 模糊）。

训练：6000 step，batch 16，Adam，L1（ROI2x 额外加 target128 L1）。

| 模型 | val L1 ↓ | val PSNR ↑ | 3 ROI 速度（ms/脸） |
|---|---|---|---|
| Base64 | 0.008389 | 35.96 | 3.56 |
| ROI2x | 0.008619 | 35.74 | 4.01 |
| ROI2x + StyleNoise/FiLM | 0.008462 | 35.88 | 8.00 |
| Base3（同深度对照） | 0.008136 | 38.10 | — |
| Base3 + StyleNoise/FiLM | 0.008141 | 38.10 | — |

结论：合成退化任务上，ROI2x（含高分辨率 128 L1）**不如**直接 64→64；StyleNoise/FiLM
在 L1 目标下几乎没有收益（Base3 对照完全相同）。额外 2x 反而更慢。

## 3. Pilot B：真实 decoder pre-detail（branch D）

手动加载备份 Skip256Color_branchD_best（iter 526318，df-ud-c）的
encoder/inter/decoder_src/decoder_dst/skip_src/skip_dst 权重，对 1500 张人脸（500 src + 1000 dst）
前向得到真实 decoder 增强前输出 pred_pre；裁 3 ROI，共 4500 训练 crop / 450 验证 crop。

训练 5000 step，batch 16，L1：

| 模型 | val L1 ↓ | val PSNR ↑ | 输出 Laplacian sharpness ↑ | 目标 sharpness |
|---|---|---|---|---|
| Base64 | 0.058638 | 22.56 | **0.05096** | 0.06788 |
| ROI2x | 0.058752 | 22.56 | 0.04263 | 0.06788 |
| ROI2x + StyleNoise/FiLM | **0.058330** | **22.61** | 0.04272 | 0.06788 |

结论：真实 pred_pre 上 StyleNoise/FiLM 让 L1 相对 Base64 降约 0.5%（0.05864→0.05833），
但 ROI2x 输出的 sharpness 反而低于 Base64（0.0426 vs 0.0510），离目标 0.0679 仍远。
2x 内部合成 + 512 L1 监督没有自动转化为 256 网格上的可见细节。

## 4. Pilot C：训练期 512 高分辨率辅助分支（不增加推理成本）

在真实 pred_pre 数据的 64 输出头上加一个只在训练时存在的 128 输出辅助头
（PixelShuffle×2 预测 target128），推理时丢弃，仅保留 64 输出。5000 step，batch 16。

| 模型 | val L1 ↓ | val PSNR ↑ | sharpness ↑ |
|---|---|---|---|
| Base3（纯 64） | 0.058380 | 22.586 | 0.05109 |
| Base3 + aux128 λ=0.5（零初始化） | 0.058385 | 22.586 | 0.05109 |
| Base3 + aux128 λ=1.0（零初始化） | 0.058383 | 22.586 | 0.05109 |
| Base3 + aux128 λ=0.5（随机初始化 aux head） | 0.058464 | 22.576 | 0.05112 |
| Base3 + aux128 λ=1.0（随机初始化 aux head） | 0.058499 | 22.573 | 0.05114 |

结论：辅助高分辨率监督对最终 64 输出几乎没有影响（零初始化时梯度到达共享 trunk 太弱，
随机初始化也仅让结果略差）。高分辨率目标并未提供可迁移到 256 输出的额外有效信号。

## 5. Pilot D：较强局部 PatchGAN（hinge + R1 + spectral norm）

真实 pred_pre ROI crop，5000 step 前测试 4000 step，batch 16，L1 weight 10，adv weight 0.2，D 32ch：

| 模型 | val L1 ↓ | val PSNR ↑ | sharpness ↑ | 目标 sharpness |
|---|---|---|---|---|
| Base3 + PatchGAN | 0.058585 | 22.555 | 0.05129 | 0.06788 |
| Base3 + StyleNoise/FiLM + PatchGAN | **0.058121** | **22.612** | 0.05134 | 0.06788 |

D 在 64×64 crop 上分离得很慢（日志中 dr/df 都接近 0，loss 长期约 2.0），
GAN 没有真正推动生成器；sharpness 基本停留在 L1 基线，Style 版仍只改善约 0.8% L1。
之前在合成数据上的弱 PatchGAN（LSGAN 2500 step）同样没有拉开差距。

## 6. Pilot E：直接 64 输出头容量/长训练对照

真实 pred_pre ROI crop，Wide64：48ch、4 个 resblock、约 17 万参数，训练 10000 step，batch 16，L1。

| 模型 | val L1 ↓ | val PSNR ↑ | sharpness ↑ | 参数 |
|---|---|---|---|---|
| Base3 32ch（5000 step，前文） | 0.058380 | 22.586 | 0.05109 | ~56k |
| Wide48 L1 10k | 0.056815 | 22.751 | **0.05110** | 169,779 |
| Wide48 + StyleNoise/FiLM L1 10k | **0.056587** | **22.792** | 0.05087 | 188,597 |

结论：单纯增加容量/训练步数能把 L1 降约 2.7%、PSNR +0.16dB，但 **sharpness 完全不变**
（0.0511，离目标 0.0679 仍远）；StyleNoise/FiLM 只再降约 0.4% L1，sharpness 还略低。
L1 最优解仍是条件均值，容量解决不了 256 网格上的“细节观感”。

## 7. 总结与对设计的影响

1. **2x 高分辨率 L1 监督本身不会提高 256 最终 L1**：最终目标仍是 256 网格，
   area 下采样后的风险最优解相同；pilot 里 ROI2x 甚至略差、sharpness 更低。
2. **训练期 512 辅助头同样没有带来可迁移增益**；如果只做 L1，高分辨率数据不改变
   256 输出头的监督信号。
3. **StyleNoise/FiLM 在纯 L1 下基本无效，在真实 pred_pre 上只有很小 L1 收益**；
   噪声/风格调制要发挥作用，必须搭配能真正推动分布匹配的目标（强 GAN/局部判别器），
   否则模型会把 noise_strength 学回 0。
4. **64×64 crop 上的局部 PatchGAN 很难训练**（D 分离慢，GAN 推动弱）；这也解释了
   旧实验里 branch C 只能有“效果但不明显”，必须依赖坐标纹理种子/强判别器设计。
5. **速度不达标**：独立 3 ROI 的 ROI2x 约 4.0ms/脸，Style 版 8.0ms/脸，超过
   “只加 1–2ms”预算。

### 建议

- **不把当前 ROI2x/StyleNoise/FiLM 方案接进 DF-UD 主模型**；不满足画质收益与速度要求。
- 若继续 256 细节，优先在真实 pred_pre 上做：
  1. 直接 64 网格的更强细节头（注意速度，可共享多 ROI/轻量深度可分离）；
  2. 全脸/更大 patch 的 GAN 目标（而不是 64×64 小 crop 的弱 D），或复用 branch D 的
     坐标纹理种子 + GAN 配方（容量实验也证实：只加 L1 容量不会提升 sharpness）；
  3. 512 数据只用于训练期强判别器/多尺度 D 或作为额外数据规模，不再把 2x 高分辨率
     L1 当成主信号。
- 暂停把 2x 内部合成作为主线；如果后续发现 512 下采样 kernel/对齐方式与 target256
  不一致，再重新评估（本 pilot 用 INTER_AREA 生成 target256）。

## 8. 产物

- 代码：
  - app/tools/detail_roi_pilot/data_prep.py
  - app/tools/detail_roi_pilot/train_eval.py
  - app/tools/detail_roi_pilot/real_data_prep.py
  - app/tools/detail_roi_pilot/real_train_eval.py
  - app/tools/detail_roi_pilot/real_aux_pilot.py
  - app/tools/detail_roi_pilot/gan_pilot.py
  - app/tools/detail_roi_pilot/real_gan_pilot.py
  - app/tools/detail_roi_pilot/visualize.py
- 数据与结果（workspace，不提交）：
  - workspace/experiments/roi_detail/
  - workspace/experiments/real_roi_detail/（real_results.json、aux_results.json、real_gan_results.json、*.png）
