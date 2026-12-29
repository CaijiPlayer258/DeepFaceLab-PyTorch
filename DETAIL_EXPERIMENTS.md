# DetailHead 实验笔记

> 模型：Skip256Color · archi df-ud-c · res 256 · e64 / ae128 / d128 / mask16 · bf16 · batch 8
> 数据：src haixiu7（~8,864 张单身份）/ dst aligned（~40,646 张）
> 运行环境：WebUI 8760，引擎控制口 6790；模型目录 `workspace/model`；备份 `workspace/model_backups`

## 关键背景 / 已踩的坑

- WebUI 训练由 `serve.py --webui --port 8760` 启动；训练进程由 server 用 Job Object 管理。
- 参数保存曾遇 `WinError 5`（os.replace 撞并发读）：已给 server 的 `/api/models/{name}/config` 与 `/api/train/start` 加 `_replace_retry`（WinError 5/32 重试 40×50ms）。
- 热改学习率曾「显示成功但没生效」：优化器实际用 `lr_cur` Parameter，旧代码只改 `opt.lr`；已在 `Trainer._apply_model_options` 同步 `lr_cur.fill_(v)`（主优化器 + D_code_opt + D_src_dst_opt；判别器 lr 封顶 3e-4）。
- `D_src` 权重校验阈值 2.0 把健康 D_src（std 比 1.95）误判 corrupt，导致重置 + 产生 corrupt 加载事件 → `ModelBase.save()` 闸门永久拒绝保存（曾白跑 ~88k iter）。已把阈值改 1.35，并把判别器模块（D_src/GAN/dis/...）从存档闸门排除。
- 全模型训练 lr 必须约 5e-5；detail-only 才用过 7e-4。全模型 lr=5e-4 或 1.5e-3 都会发散（loss→3.0，g_gan→300 等）。
- GAN：曾因 `gan_power` 实际=1.0 + lr 放大 + 残差无界导致雪崩。已加护栏：
  - DetailHead FiLM γ/β 用 tanh 限幅 ±0.5；
  - 残差 `d = 0.15*tanh(d/0.15)` 软限幅 ±0.15；
  - `G_gan_loss` clamp 上限 4（原 20）；判别器 lr 热改封顶 3e-4；
  - 当前分支实验期间 GAN 关闭 `gan_power=0`。
- 随机扭曲：`freeze_non_detail=True`（冻结全部 decoder、只训 DetailHead）时 dst 侧强制 `random_warp_dst=False`（src 原本仍可扭曲）。分支 A 后决定 `random_warp=False`（src/dst 都不扭曲，因为 Δ 需要 target 与 pre 对齐；扭曲会引入错位高频鬼影）。
- 关键事实：DFL merge/推理时模型只拿到 dst 输入图；src 身份在 encoder/inter 训练分布与 decoder_src 权重/特征里，拿不到 src 原图做参考。因此「src 身份的细节」必须从 src 侧表示生成，不能空间搬 dst 的 Δ。

## 实验时间线

### 0. 小 DetailHead（阶段早期）
- 16ch 3×3→3×3→1×1，2,819 参数，高通（3×3→9×9）+ detail_pre 0.5；
- detail-only 冻结时 Δ 残差 RMS 仅 ~0.0025–0.0043，低频占比 1%（高通下），HF L1 几乎没降 → 细节弱。
- 去掉高通改全频匹配：delta RMS ~0.0054–0.0069，低频占比 36–55%，仍偏弱。

### 1. 容量升级（B 方案）+ 稳定性
- DetailHead 扩为 48 通道 3×3×5（d=2/4 空洞，RF≈21×21）+ 48→24→3、全局 FiLM 材质分支（64 维材质码 + GAP 上下文 → γ/β），单头 108,611 参数，双头 217,222。
- **单图过拟合测试**：复制模型 SkipFitTest，src=dst=workspace/haixiu7/00036.jpg，batch=4，lr=7e-4，detail_hf=1.3，GAN off，~5000 步：
  - 遮罩内 L1 误差 0.025–0.030 → 0.014–0.019（降 35–45%）；|err|>0.1 像素 2.7–4.5% → 0.9–1.6%；detail 残差 RMS 0.006 → 0.014–0.019（2.5–3×）；
  - 但停在 ~0.015 没到 0（部分过拟合）；tanh 限幅未卡（|d|>0.135 仅 0.1–0.3%）；剩余误差在 detail 活跃区，不是 mask 门控。
  - 结论：有拟合能力（能变大胆），但 108k 容量/目标仍不足以精确记住单图；主训练显弱更多是泛化/平均解。
- 尝试放大 lr 1.5e-3 + detail_hf 2.0 导致发散（当时 gan_power 实际 1.0，D lr 也×3）→ 强杀未保存、回滚，自此加护栏并关 GAN。

### 2. 条件输入 + 输入图像分支（失败/走偏）
- 给 DetailHead 加 decoder 特征（256→16 1×1）+ 预测 mask + CoordConv x/y；单头 120,931 参数。
- 又加原始输入图 3ch（cond_img）：单头 122,227 参数，总可训练 244,454。
- 恢复 decoder 训练（freeze_non_detail=False，lr=5e-5）→ 人脸又变糊；按用户要求回滚到解冻前存档（autobackup/02，iter 205,162；decoder 冻结权重）。
- 回滚方式：用 autobackup/02 覆盖 encoder/inter/decoder_src/decoder_dst/skip_*，detail 头与 optimizer 保留当前（形状兼容）。
- 结论：直接把原图当 cond_img 会让后处理学「照抄原图」：
  - dst 不扭曲时（图一）：增强后≈原图（纯复制）；
  - swap（图二）：把 dst 输入特征错位贴到 src 脸上 → 既非 src 也非 dst 的噪声/轮廓。
- **decoder 冻结基线备份**：`workspace/model_backups/Skip256Color_decoder_frozen_baseline_20261229-002409/`（15 文件，~1.5GB，含 README）。分支实验都从这里/当前冻结 decoder 出发。

### 3. 分支 A：显式残差 Δ（高通 → 去高通）
- 思路：`Δ = target − decoder 原始输出(pre)`；把 Δ 作为 DetailHead 的 cond_img 输入；训练用各自分支 target/pre，swap/merge 用 dst 分支 Δ_dst。
- 实现：新增 `_detail_delta`；train / split / XLA / AE_view / onGetPreview 全部传 target_src/target_dst；AE_merge 用 warped_dst 与 decoder_dst 输出算 Δ_dst。
- 先做 9×9 高通 Δ_hp：测 Δ 构成（iter≈213,313）遮罩内 low-freq 占 L1 78–79%，HP9 只占 43–47%，mean RGB shift 0.043(SS)/0.016(DD) → 高通只保细节不改颜色。
- 用户明确：颜色改不改不重要，重要的是「这个身份、有这个细节」，且试了高通版没什么效果 → 去掉高通，直接喂全频 Δ（`cbf7adc8`），reset detail 头/optimizer 从头跑。
- 结果（用户观察，iter 到 ~217,667）：**没什么效果**。分支 A 判定失败，已停，进入分支 B。
- 注意：Δ_dst 的细节本质是 dst 身份的；高通不改变身份归属。

### 4. 分支 B（进行中）：身份细节来自 src 侧特征 + 材质 FiLM（无空间 Δ/原图输入）
- 目标：swap 细节属于 src 身份（这是模型里 decoder_src 应有的身份/材质），不靠搬 dst 的 Δ。
- 设计：
  - DetailHead 不接收 Δ/原图空间输入（`detail_cond=none`，_detail_delta 直接返回 None → cond_img 零通道）；
  - 输入保留：预测图 + mask + CoordConv + **decoder 特征（16ch）**；
  - 细节由 decoder 特征（含 src 身份/姿态）+ DetailHead 内可学习全局材质分支（GAP→FiLM 材质码）生成；
  - detail_src / detail_dst 分开学（各自材质/身份）；
  - 训练：decoder 全冻结（freeze_non_detail=True）、random_warp=False（对齐）、lr=7e-4、detail_hf_power=1.3 全频 L1、GAN off；
  - swap/preview 时 detail_src 用 decoder_src 的 swap 输出与特征，不再使用 dst 原图/Δ。
- 配置开关：dat 里 `detail_cond = 'none'`（默认 'delta' 为分支 A）；启动日志 `[DETAIL] 条件模式 detail_cond=...`。
- 状态：从零初始化 detail 头/optimizer 开始跑，待观察。

## 常用命令/位置

- 备份目录：`workspace/model_backups/`
- 配置接口：`GET/POST http://127.0.0.1:8760/api/models/Skip256Color/config`
- 训练状态：`GET http://127.0.0.1:8760/api/train/status`；日志：`workspace/.cache/_train_last.log`
- 关键提交：`6c97a4de`(B方案108k) · `aac0e073`(护栏) · `44db3fa9`(输入图分支+全模型) · `6eac6e9f`(dst不扭曲) · `2fd71c24`(分支A Δ_hp) · `cbf7adc8`(分支A 去高通)

### 5. 分支 B 结果（失败）
- 训练到 iter ≈ 327,353（用户观察很久）：**不太行/没啥效果**，已停。
- 结论：仅靠 decoder 特征 + 单材质 FiLM、无空间来源、无 GAN 时，detail 头仍学不到可见细节（大概率仍收敛到安全平均解/幅度很小）。

### 6. 分支 C（进行中）：分支 B + 正规 GAN（护栏版，判别器 dims32）
- 动机：B 证明纯回归目标下细节起不来；GAN 是打破平均解的手段。之前 GAN 雪崩是 gan_power=1.0 + lr×3 + 无残差限幅导致，现在护栏都在：残差 tanh ±0.15、FiLM ±0.5、G_gan clamp 4、判别器 lr 封顶 3e-4（本次补到 init：D_code_opt / D_src_dst_opt 初建 lr = min(lr, 3e-4)）。
- 配置：
  - detail_cond='none'（同 B，不用 Δ/原图空间输入）
  - freeze_non_detail=True（decoder 全冻结）、random_warp=False、lr=7e-4、detail_hf_power=1.3
  - **gan_power=0.1**、gan_patch_size=16、**gan_dims=32**（D_src ~更大；GAN.pth/GAN_opt 删除，全新判别器）
  - detail_src/detail_dst 与 optimizer 重新零初始化
- 日志验证点：`[GAN] D_src 构建：patch=16 dims=32`、`[DETAIL] detail_cond=none`、`[FREEZE] 只训练 DetailHead`、loss 里出现 gan/d_gan/g_gan。
- 若仍不行，后续候选：VQ 多材质码本/随机纹理 latent、Gram/感知损失、恢复 decoder 训练（全模型 lr 5e-5）。

### 7. 分支 C 结果（有效果但不明显）
- 跑到 iter ≈ 412,405（约 85k 步，用户观察）：**有效果但仍旧不明显**。
- 数据（iter 412,281）：
  - 残差 RMS：SS 0.0067 / DD 0.0096 / SD 0.0070
  - 遮罩内 L1：SS 0.0247→0.0248（基本没降）、DD 0.0448→0.0428、SD 0.0700→0.0685
  - 梯度幅值：SS pre 0.1168→post 0.1184（target 0.1375）；DD 0.1208→0.1180（target 0.1766）；SD 0.1022→0.1025（target 0.1766）
  - 残差饱和 |d|>0.135：0.00% → tanh ±0.15 不是瓶颈
  - GAN 已学到判别力：gap≈+0.24~0.28，gain≈0.5~0.8（D |w|=137），但 DetailHead 生成幅度仍小、G 有效但没原料。
- 结论：GAN 方向有效；瓶颈是 DetailHead 缺少生成高频纹理的「原料/基底」，纯 decoder 低维特征做不出足够高频。

### 8. 分支 D（进行中）：分支 C + 高频坐标纹理种子
- 改动：DetailHead 加 tex_proj: Conv1×1(16→48)，输入固定坐标 sin/cos 基（8 对频率：3, 7/5, 13/9, 23/17 等 → 16ch）；注入 FiLM 后的特征再进 c6/c7。
  - **tex_proj 零初始化 + 0.1 缩放**：起点恒等，避免随机纹理一步打满 tanh；让纹理种子慢慢长出来。
  - 第一次尝试保留强 D（|w|=137）配新 G 头 → G_gan 冲到 22–26、mse 0.05、画面崩，已强杀并回滚；随后重置 D 全新 co-train。
- 配置：detail_cond=none、freeze_non_detail=True、random_warp=False、lr=7e-4、detail_hf_power=1.3、**gan_power=0.05**、gan_patch=16、gan_dims=32、全新 D_src/GAN_opt、detail 头/optimizer 全新零初始化。
- 启动 + 75s 稳定性：src≈0.29–0.32 / mse≈0.0037–0.0041（正常），D co-train gap 0→0.003，3.5 it/s。
- 待观察：纹理种子能否给 GAN 提供高频原料、让细节明显起来。

### 9. 分支 D 结果（目前最好，已停止并备份）
- 用户观察：**目前效果较好的一个**。
- 停在 iter ≈ 526,313；loss src≈0.263 / dst≈0.589，3.9 it/s。
- 备份：`workspace/model_backups/Skip256Color_branchD_best_20261229-210251/`（15 文件 ~1.5GB，含 README）。
- 最终结构：DetailHead 48ch 空洞卷积（RF≈21×21）+ 全局 FiLM 材质分支 + **16ch 固定 sin/cos 坐标高频纹理种子**（tex_proj 1×1 16→48，零初始化 + 0.1 缩放）；decoder 全冻结；detail_cond=none；random_warp=False；lr=7e-4；detail_hf=1.3；GAN gan_power=0.05 / patch16 / dims32，D 与 G 从头共同训练。

## 信息论视角小结

- 原图 x 的熵分为「低频结构/身份/姿态」与「高频纹理」；encoder/inter/decoder 是有损压缩，decoder 输出 z 基本丢掉了高频细节 → 条件熵 H(x_high | z) 大。
- MSE/L1/DSSIM 的最优解是条件期望 E[x_high | z]（安全平均），即使网络容量大也只会输出均值 → 模糊、没纹理；GAN 改变了目标（分布匹配/JS 散度），把输出拉向真实纹理流形，减少 mode-averaging。
- 分支 B 只有 z（低维语义）+ 材质 FiLM：没有高频自由度，条件分布近似无信息，GAN 也推不动（残差 RMS ~0.007）。
- 分支 A 的 Δ=target−pre 信息量足够（MI 高），但 swap 时用的是 dst 的 Δ → 含的是 dst 身份细节（错误侧信息），位置/身份错配成噪声。
- 分支 C = B + GAN：判别器提供了真实纹理先验（数据集流形信息），所以有效果；但生成器没有高频原料，输出熵上不去。
- 分支 D = C + 高频坐标基纹理种子：坐标基是确定性的高频函数空间基底（结构先验），tex_proj 学系数，GAN 用判别器里的数据集统计去筛选/塑形 → 解码器给低频身份/姿态，纹理种子给高频自由度，GAN 提供真实感先验；三者组合效果最好。
- 进一步提升方向（若继续）：随机 latent/噪声注入（提高纹理多样性/熵）、多材质 VQ codebook、更多频段/多尺度纹理基、更大判别器/多尺度 D；注意保持像素损失锚定与护栏防止分布跑偏。
