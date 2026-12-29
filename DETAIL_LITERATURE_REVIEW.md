# 后处理细节增强（DetailHead）相关论文检索报告

> 对应我们的实验记录：DETAIL_EXPERIMENTS.md（分支 A/B/C/D）、信息论小结、SKIP_COLOR_REPORT.md
> 检索目的：用现有论文对照/解释我们观察到的现象（无 GAN 安全平均、GAN 有效但缺高频原料、显式纹理种子 + GAN 效果最好、身份信息归属），并给出下一步可借鉴的方法。

## 0. 我们的问题与结论（检索前）

- 设定：冻结 AE decoder，只在输出像素上加一个后处理残差头 DetailHead 补细节；推理/merge 时只有 dst 输入，src 身份来自 decoder_src 的权重/特征。
- 观察：
  - 分支 A（显式差异 Δ=target−decoder输出；swap 用 Δ_dst）：失败 —— dst 的细节/错位残差，不是 src 身份细节。
  - 分支 B（仅 decoder 特征 + 材质 FiLM，无 GAN）：失败 —— 像素回归收敛到条件平均，残差 RMS≈0.007。
  - 分支 C（B + 护栏版 GAN，dims32）：有效果但不明显 —— GAN 判别器学到区分力（gap≈0.27），但 DetailHead 缺高频原料。
  - 分支 D（C + 16ch sin/cos 高频坐标基纹理种子，零初始化 0.1 缩放）：目前最好。
- 信息论解释：decoder 有损压缩丢掉高频熵；MSE/L1 最优解是条件期望（模糊均值）；GAN 改变目标为分布匹配，但生成器需要高频自由度/先验来源；A 是错误身份侧信息。

## 1. 盲人脸修复：生成先验（与我们最相关的任务）

1. **GFPGAN: Towards Real-World Blind Face Restoration with Generative Facial Prior** (Wang et al., CVPR 2021)
   - https://arxiv.org/abs/2101.04061
   - 用预训练 StyleGAN2 作为 facial prior，SFT 注入 decoder；配合 ArcFace identity loss。细节来自生成先验而非像素回归 —— 对应我们 C/D「GAN/先验给真实纹理流形」。
2. **GPEN: GAN Prior Embedded Network for Blind Face Restoration in the Wild** (Yang et al., CVPR 2021)
   - https://arxiv.org/abs/2105.06070
   - 把预训练 GAN 直接嵌入解码器恢复细节；说明「decoder + 生成先验」是有效路线。
3. **PSFRGAN: Progressive Semantic-Aware Style Transformation for Blind Face Restoration** (Chen et al., CVPR 2021)
   - https://arxiv.org/abs/2009.08709
   - 语义解析 + 风格变换；区域/语义条件控制细节 —— 对应我们 mask/CoordConv/decoder feat 条件输入的必要性。
4. **DFDNet: Blind Face Restoration via Deep Multi-scale Component Dictionaries** (Li et al., ECCV 2020)
   - https://arxiv.org/abs/2008.00418
   - 五官/组件字典提供细节（component dictionary）—— 对应「材质/部件码本」方向。
5. **HiFaceGAN: Face Renovation via Collaborative Suppression and Replenishment** (Yang et al., 2020)
   - https://arxiv.org/abs/2005.05005
   - 多阶段 GAN 协同抑制/补充；早期 GAN 细节增强路线。
6. **VQFR: Blind Face Restoration with Vector-Quantized Dictionary and Parallel Decoder** (Gu et al., ECCV 2022)
   - https://arxiv.org/abs/2205.06803
   - 高质量 VQ 字典 + 并行的内容/纹理双 decoder，纹理分支直接学高点细节 —— 强烈支持我们下一步做「VQ 材质码本 + 细节分支」。
7. **CodeFormer: Towards Robust Blind Face Restoration with Codebook Lookup Transformer** (Zhou et al., NeurIPS 2022)
   - https://arxiv.org/abs/2206.11253
   - codebook lookup + Transformer；保真度/质量可调 —— 码本先验 + 可控细节强度。
8. **RestoreFormer: High-Quality Blind Face Restoration from Undegraded Key-Value Pairs** (Wang et al., CVPR 2022)
   - https://www.openaccess.thecvf.com/content/CVPR2022/html/Wang_RestoreFormer_High-Quality_Blind_Face_Restoration_From_Undegraded_Key-Value_Pairs_CVPR_2022_paper.html
   - 高质量人脸 key-value 字典 + 多头注意力；用「未退化记忆」补细节。
9. **RestoreFormer++: Towards Real-World Blind Face Restoration from Undegraded Key-Value Pairs** (TPAMI 2023)
   - https://arxiv.org/abs/2308.07228
   - 上一工作的扩展，真实场景鲁棒性。
10. **DMDNet: Learning Dual Memory Dictionaries for Blind Face Restoration** (TPAMI 2022)
    - https://arxiv.org/abs/2210.08160
    - 全局/局部双记忆字典，显式存储细节与身份先验。
11. **DiffBIR: Towards Blind Image Restoration with Generative Diffusion Prior** (Lin et al., ECCV 2024)
    - https://arxiv.org/abs/2308.15070
    - 扩散模型生成先验恢复细节；未来更强生成器路线。
12. **SUPIR: Scaling Up to Excellence — Practicing Model Scaling for Photo-Realistic Image Restoration** (Yu et al., CVPR 2024)
    - https://arxiv.org/abs/2401.13627
    - 大规模扩散复原模型；说明 scaling + 生成先验的上限。

## 2. 人脸交换：身份与细节

13. **FaceShifter: Towards High Fidelity And Occlusion Aware Face Swapping** (Li et al., CVPR 2020)
    - https://arxiv.org/abs/1912.13457
    - AAD 层与身份编码器提升身份/细节保真，强调身份特征不是简单贴纹理。
14. **HifiFace: 3D Shape and Semantic Prior Guided High Fidelity Face Swapping** (Wang et al., IJCAI 2021)
    - https://arxiv.org/abs/2106.09965
    - 3D 形状 + 语义先验 + identity loss；姿态/身份与细节解耦。
15. **SimSwap: An Efficient Framework For High Fidelity Face Swapping** (Chen et al., 2021)
    - https://arxiv.org/abs/2106.06340
    - ID 注入模块保身份；人脸交换中细节/身份由 ID loss 约束，非空间搬残差。
16. **FaceDancer: Pose- and Occlusion-Aware High Fidelity Face Swapping** (Rosberg et al., WACV 2023)
    - https://arxiv.org/abs/2210.10473
    - 姿态/遮挡感知；强调姿态对齐对生成细节的影响（对应我们分支 A 错位成噪声）。
17. **E4S: Fine-grained Face Swapping via Editing With Regional GAN Inversion** (Yang et al., 2023)
    - https://arxiv.org/abs/2310.15081
    - 把结构/纹理解耦成区域 StyleGAN latent（脸/头发等），分区域编辑 —— 对应我们「身份纹理码/材质码」与区域条件。
18. **RSGAN: Face Swapping and Editing using Face and Hair Representation in Latent Spaces** (Natsume et al., 2018)
    - https://arxiv.org/abs/1804.03447
    - 人脸/头发 latent 分离编辑，早期解耦纹理码思想。

## 3. 超分、GAN/感知损失、感知-失真理论

19. **SRGAN: Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network** (Ledig et al., CVPR 2017)
    - https://arxiv.org/abs/1609.04802
    - 对抗损失 + perceptual loss 恢复高频纹理 —— 对应我们 C/D 用 GAN 打破平均解。
20. **ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks** (Wang et al., ECCVW 2018)
    - https://arxiv.org/abs/1809.00219
    - RRDB、去掉 BN、perceptual loss；细节/纹理真实感。
21. **Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data** (Wang et al., ICCVW 2021)
    - https://arxiv.org/abs/2107.10833
    - 现实退化建模 + 强 GAN 训练；对数据/退化与稳定性有参考价值。
22. **Perceptual Losses for Real-Time Style Transfer and Super-Resolution** (Johnson et al., ECCV 2016)
    - https://arxiv.org/abs/1603.08155
    - 特征感知损失替代像素 MSE；可替代/补充我们的 DSSIM/L1。
23. **The Perception-Distortion Tradeoff** (Blau & Michaeli, CVPR 2018)
    - https://arxiv.org/abs/1711.06077
    - 理论：降低 distortion 与提高 perceptual quality 存在冲突；MSE 最优会模糊，GAN/感知目标换真实感 —— 支撑我们信息论总结。
24. **LPIPS: The Unreasonable Effectiveness of Deep Features as a Perceptual Metric** (Zhang et al., CVPR 2018)
    - https://arxiv.org/abs/1801.03924
    - 感知度量；可做细节/纹理的稳定损失（比弱 GAN 更稳）。
25. **pix2pix: Image-to-Image Translation with Conditional Adversarial Networks** (Isola et al., CVPR 2017)
    - https://arxiv.org/abs/1611.07004
    - L1 + PatchGAN；对应我们 D_src patch 判别器与重建损失的平衡。
26. **ArcFace: Additive Angular Margin Loss for Deep Face Recognition** (Deng et al., CVPR 2019)
    - https://arxiv.org/abs/1801.07698
    - 人脸身份 loss；GFPGAN 等用其保身份 —— 我们后续可加 ID loss 约束细节不伤身份。
27. **Deep Residual Learning for Image Recognition** (He et al., CVPR 2016)
    - https://arxiv.org/abs/1512.03385
    - 残差连接基础；对应 SkipFusion color 的残差加法与 DetailHead 的 img+d。

## 4. 纹理合成、StyleGAN 噪声与高频细节

28. **StyleGAN2: Analyzing and Improving the Image Quality of StyleGAN** (Karras et al., CVPR 2020)
    - https://arxiv.org/abs/1912.04958
    - style modulation（AdaIN/FiLM）+ 逐层 noise input 控制细节/纹理；对应我们的 FiLM 材质码 + 纹理种子方向；噪声输入还能提升纹理多样性（我们下一步）。
29. **Towards Universal Texture Synthesis by Combining Texton Broadcasting with Noise Injection in StyleGAN-2** (2022)
    - https://arxiv.org/abs/2203.04221
    - 在 StyleGAN2 中注入 texton/噪声生成通用纹理 —— 支持我们分支 D 的纹理基/噪声种子，且提示可加入随机噪声而非固定坐标基。
30. **Texture Synthesis Using Convolutional Neural Networks** (Gatys et al., NeurIPS 2015)
    - https://arxiv.org/abs/1505.07376
    - Gram 矩阵纹理统计；对应全局材质/纹理统计约束的早期理论。
31. **Texture Networks: Feed-forward Synthesis of Textures and Stylized Images** (Ulyanov et al., ICML 2016)
    - https://arxiv.org/abs/1603.03417
    - 前馈纹理合成；纹理可来自固定/随机输入 + 卷积生成器。
32. **VQGAN: Taming Transformers for High-Resolution Image Synthesis** (Esser et al., CVPR 2021)
    - https://arxiv.org/abs/2012.09841
    - VQ codebook 学习高质量局部纹理基元 —— 对应 VQ 材质码本。
33. **VQ-VAE: Neural Discrete Representation Learning** (van den Oord et al., NeurIPS 2017)
    - https://arxiv.org/abs/1711.00937
    - 离散码本基础。
34. **Face super resolution with a high frequency highway** (IET Image Processing)
    - https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/ipr2.13195
    - 显式高频通路注入；对应我们坐标 sin/cos 高频种子给生成器提供高频自由度。

## 5. 信息论 / 生成模型基础

35. **The Information Bottleneck Method** (Tishby et al., 2000)
    - https://arxiv.org/abs/physics/0004057
    - 压缩与相关信息权衡；decoder 瓶颈丢高频熵的理论框架。
36. **Deep Learning and the Information Bottleneck Principle** (Tishby & Zaslavsky, 2015)
    - https://arxiv.org/abs/1503.02406
    - 深度网络逐层信息压缩/丢弃；解释低维 inter 不保高频。
37. **Generative Adversarial Nets** (Goodfellow et al., NeurIPS 2014)
    - https://arxiv.org/abs/1406.2661
    - 对抗训练/分布匹配基础。

## 6. 与我们实验的对应关系

| 我们的观察/分支 | 论文依据 | 结论/启发 |
|---|---|---|
| B 无 GAN 只出平均解 | Perception-Distortion Tradeoff；SRGAN/ESRGAN | MSE/L1 最优=条件均值；需要 GAN/感知目标才出纹理 |
| C GAN 有效但弱 | SRGAN/ESRGAN/PatchGAN；StyleGAN2 | GAN 提供真实纹理先验；但生成器还需高频自由度/原料 |
| D 纹理种子有效 | StyleGAN2 noise input；Texton Broadcasting；HF Highway | 坐标/噪声高频基能给生成器原料，GAN 塑形；可加随机噪声提升多样性 |
| A Δ_dst 失败 | FaceShifter/HifiFace/E4S/SimSwap；VQFR/GFPGAN | 细节必须来自正确的身份先验/纹理码；dst 残差是错误侧信息/错位 |
| 下一步材质码本 | VQFR、CodeFormer、RestoreFormer、DMDNet、VQGAN | VQ texture codebook + 细节分支；多材质原型避免单一平均纹理 |
| 身份约束 | ArcFace、GFPGAN、HifiFace | 加 ID loss / 感知 loss，防细节改变身份 |
| SkipFusion color 成功 | ResNet 残差学习；色彩/光照低频先验 | 残差连接 + 低频颜色场注入是稳定有效的色彩修正方法 |

## 7. 建议的下一步（按论文启发）

1. **VQ 材质码本**（VQFR/CodeFormer/RestoreFormer/DMDNet 路线）：Learnable codebook K×D，按 decoder 特征/区域选码（或 attention 混合），替代单个 FiLM 材质码，增加纹理多样性/输出熵。
2. **随机噪声/隐变量注入**（StyleGAN2/texton noise）：把 D 的固定 sin/cos 坐标基扩展为「坐标基 + per-sample 随机纹理 latent/noise」，既保留高频自由度又避免所有脸贴同一固定纹理；GAN 训练。
3. **感知/身份损失**：LPIPS（1801.03924）或 ArcFace ID loss（1801.07698）约束，避免细节/身份漂移；比纯像素损失更稳定。
4. **频率/多尺度**：高频 highway（IET）与多尺度 D/判别器、wavelet/高频 L1 辅助。
5. **扩散先验**（DiffBIR/SUPIR）：如果继续追真实感细节，可作为更新一代生成先验；但改动量大，且需固定推理/显存评估。
6. **数据退化建模**（Real-ESRGAN）：检查我们 dst/src 数据本身的分辨率/压缩上限；如果目标本身没有高频，模型只能靠先验补。
