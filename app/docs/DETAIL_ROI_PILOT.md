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
- 真实 DF-UD decoder pre-detail 输出作为输入的难度是否不同；
- 额外推理耗时是否在可接受范围。

## 2. 两个 Pilot

### A. 合成退化 pilot（512 目标裁 ROI）

数据：从 src/dst 随机抽 4000 张人脸（2000+2000），3 个 ROI（左眼+眉、右眼+眉、嘴），
共 12000 训练 crop / 720 验证 crop。ROI 128×128（512 尺度），target64 为 area 下采样，
input64 为 target64 先 area 下采样到 32 再 bilinear 上采样到 64（模拟 decoder 模糊）。

模型：BaseNet（64→64，2 resblock）、ROINet（64→128 PixelShuffle×2，3 resblock）、
ROINetStyle（+ 可学习 per-block noise_strength + FiLM）。
训练：6000 step，batch 16，Adam，L1。

| 模型 | val L1 ↓ | val PSNR ↑ | 3 ROI 速度（ms/脸） |
|---|---|---|---|
| Base64 | 0.008389 | 35.96 | 3.56 |
| ROI2x | 0.008619 | 35.74 | 4.01 |
| ROI2x + StyleNoise/FiLM | 0.008462 | 35.88 | 8.00 |
| Base3（同深度对照） | 0.008136 | 38.10 | — |
| Base3 + StyleNoise/FiLM | 0.008141 | 38.10 | — |

结论：合成退化任务上，ROI2x（含高分辨率 128 L1）**不如**直接 64→64；StyleNoise/FiLM
在 L1 目标下几乎没有收益（Base3 对照完全相同）。额外 2x 反而更慢。

### B. 真实 decoder pre-detail pilot

从备份主模型 Skip256Color_branchD_best（iter 526318，df-ud-c）手动加载
encoder/inter/decoder_src/decoder_dst/skip_src/skip_dst 权重，对 1500 张人脸（500 src + 1000 dst）
前向得到真实 decoder 增强前输出 pred_pre；同样裁 3 ROI，共 4500 训练 crop / 450 验证 crop。

| 模型 | val L1 ↓ | val PSNR ↑ | 输出 Laplacian sharpness ↑ | 目标 sharpness |
|---|---|---|---|---|
| Base64 | 0.058638 | 22.56 | 0.05096 | 0.06788 |
| ROI2x | 0.058752 | 22.56 | 0.04263 | 0.06788 |
| ROI2x + StyleNoise/FiLM | **0.058330** | **22.61** | 0.04272 | 0.06788 |

结论：真实 pred_pre 上 StyleNoise/FiLM 让 L1 相对 Base64 降约 0.5%（0.05864→0.05833），
但 ROI2x 输出的 sharpness 反而低于 Base64（0.0426 vs 0.0510），离目标 0.0679 仍远。
2x 内部合成 + 512 L1 监督没有自动转化为 256 网格上的可见细节。

### C. 弱 PatchGAN 附加 pilot（合成）

在 Base64 / ROI2x_style 上加 3 层 PatchD（24/48ch，LSGAN，l1_w=100）训练 2500 step：

- base64_gan：L1 0.008550，PSNR 37.67，sharp 0.0547
- roi2x_style_gan：L1 0.008616，PSNR 37.60，sharp 0.0546
- 目标 sharp 0.0683

该配置下 D 较弱（D loss 很快到 0.25），GAN 没有拉开差距；需要重新调 D/loss/步数。

## 3. 结论与对设计的影响

1. **2x 高分辨率 L1 监督本身不会提高 256 最终 L1**：最终目标仍是 256 网格，
   area 下采样后的风险最优解相同；pilot 里 ROI2x 甚至略差、sharpness 更低。
   这和设计文档里的信息论分析一致：放大再缩小是线性操作，不能凭空增加 256 输出细节。
2. **StyleNoise/FiLM 在纯 L1 下基本无效，在真实 pred_pre 上只有很小 L1 收益**；
   噪声/风格调制要发挥作用，必须搭配能推动分布匹配的目标（强 GAN/局部判别器），
   否则模型会把 noise_strength 学回 0。
3. **速度不达标**：独立 3 ROI 的 ROI2x 约 4.0ms/脸，Style 版 8.0ms/脸，超过
   “只加 1–2ms”预算；若要进主模型必须合并 ROI 前向/降通道/只对双眼+嘴共享网络。
4. 下一步不能直接把当前 ROI2x 接进 DF-UD；应先做：
   - 真实 pred_pre 上强局部 PatchGAN（+ R1/EMA）与更强 64 输出头；
   - 对比“直接 64 细节头 + 噪声/风格” vs “ROI2x + 学习下采样”；
   - 或者把 ROI2x 仅作为训练期辅助分支，推理仍走 64 网格。

## 4. 产物

- 代码：
  - app/tools/detail_roi_pilot/data_prep.py
  - app/tools/detail_roi_pilot/train_eval.py
  - app/tools/detail_roi_pilot/real_data_prep.py
  - app/tools/detail_roi_pilot/real_train_eval.py
  - app/tools/detail_roi_pilot/gan_pilot.py
  - app/tools/detail_roi_pilot/visualize.py
- 数据与结果（workspace，不提交）：
  - workspace/experiments/roi_detail/results.json、results_1k.json、pilot_models.pt、pilot_compare.png
  - workspace/experiments/real_roi_detail/data/、real_results.json、real_pilot_models.pt、real_compare.png
