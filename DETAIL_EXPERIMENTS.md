# DetailHead 后处理细节增强实验报告

> 模型：Skip256Color（df-ud-c） · 分辨率 256 · e_dims=64 / ae_dims=128 / d_dims=128 / d_mask_dims=16 · bf16 · batch 8
> 数据：src = workspace/haixiu7（单身份，8,864 张）/ dst = workspace/data_dst/aligned（40,646 张）
> 环境：WebUI http://127.0.0.1:8760（serve.py --webui --port 8760）；引擎控制口 127.0.0.1:6790
> 相关文档：SKIP_COLOR_REPORT.md（颜色残差跳跃）、DETAIL_LITERATURE_REVIEW.md（论文调研）

## 目录

1. [摘要与结论](#sec-1)
2. [研究目标与问题定义](#sec-2)
3. [信息论分析框架](#sec-3)
4. [实验平台、基础设施与关键修复](#sec-4)
5. [前置实验与能力验证（实验 0a–0f）](#sec-5)
6. [正式分支实验（实验 A / B / C / D / E / F / G / H）](#sec-6)
   - [实验 A：显式残差 Δ（高通 → 去高通）](#exp-a)
   - [实验 B：仅 decoder 特征 + 材质 FiLM（无空间 Δ/原图）](#exp-b)
   - [实验 C：实验 B + 护栏版 GAN（dims 32）](#exp-c)
   - [实验 D：实验 C + 高频坐标纹理种子（当前最好）](#exp-d)
   - [实验 E：实验 D + K=8 材质码本（已暂停）](#exp-e)
   - [实验 F：遮罩融合模块 FusionHead（已移除回退）](#exp-f)
   - [实验 G：FlowFusion 几何对齐（已移除回退）](#exp-g)
   - [实验 H：FlowFusion 干净版（固定 mask + 仅 flow）（进行中）](#exp-h)
7. [实验横向对比总表](#sec-7)
8. [信息论统一解释](#sec-8)
9. [论文与文献对照](#sec-9)
10. [当前最佳资产与复现说明](#sec-10)
11. [下一步计划](#sec-11)
12. [实验记录模板与规范](#sec-12)

---

<a id="sec-1"></a>

## 1. 摘要与结论

本课题研究：在 SAEHD 模型的 AE 解码器（decoder）输出之后，加一个轻量的后处理残差模块 DetailHead，提升重建/换脸图的高频细节和纹理质感。

- 我们完成了从 2,819 参数小头 → 12 万参数空洞卷积 + 全局 FiLM 头的结构演进，并系统做了四个正式分支实验：
  - 实验 A：显式残差 Δ = target − decoder 输出（高通版 / 全频版）→ 失败/无明显效果
  - 实验 B：仅 decoder 特征 + 可学习材质 FiLM（无空间来源、无 GAN）→ 失败
  - 实验 C：B + 护栏版 GAN（gan_power=0.1、gan_dims=32、D lr 封顶 3e-4）→ 有效果但不明显
  - 实验 D：C + 16 通道 sin/cos 坐标高频纹理种子（零初始化、0.1 缩放）+ GAN 0.05 → 目前效果最好
- 关键结论：
  1. decoder 是有损压缩链路，高频细节条件熵高；MSE/L1/DSSIM 的最优解是条件均值（安全平均、模糊）。
  2. GAN 是必要的真实纹理驱动（改变目标为分布匹配），但生成器必须有高频原料/自由度，否则 GAN 推不动（分支 C 残差 RMS 仅 0.0067–0.0096、饱和 0%、梯度幅值几乎不变）。
  3. 身份细节不能靠空间搬 dst 的残差（分支 A 失败）：推理时只有 dst 输入，src 身份信息在 decoder_src 权重/特征里；Δ_dst 是错误身份侧信息，只会造成 dst 细节/错位噪声。
  4. 单图过拟合测试证明 DetailHead 具有拟合能力（遮罩内 L1 降 35–45%，残差 RMS 放大 2.5–3 倍），瓶颈不在纯容量，而在条件分布的多峰性、高频信息源和 GAN 驱动。
  5. 分支 D 的坐标高频基给 GAN 提供了高频原料；当前最佳模型已停止并备份。

---

<a id="sec-2"></a>

## 2. 研究目标与问题定义

### 2.1 任务背景

SAEHD（DF-UD 架构）的推理路径：

    输入人脸 x → encoder → inter（128 维隐空间） → decoder → 重建/换脸图 pred

- inter 的 128 维瓶颈主要负责保留身份、姿态、五官结构，颜色/光照与细微纹理容易丢失。
- 我们想要一个后处理模块（不改变 encoder/inter/decoder 主体布局），在 pred 上补细节：
  - 保持身份/结构正确（decoder 冻结时主体输出不被破坏）；
  - 细节看起来真实，与当前身份/姿态/光照一致，而不是「贴一层平均纹理」或「dst 原图噪声」；
  - 训练尽量便宜，能只训练后处理模块（detail-only）快速迭代。

### 2.2 模型与数据配置

| 项目 | 值 |
|---|---|
| 模型名 | Skip256Color |
| 架构 | df-ud-c（-c = SkipFusion color 低频颜色跳跃 + DetailHead 细节残差头） |
| 分辨率 | 256 |
| e_dims / ae_dims / d_dims / d_mask_dims | 64 / 128 / 128 / 16 |
| 精度 | bf16 |
| batch size | 8 |
| masked_training | True |
| random_warp（最终分支 A/B/C/D） | False |
| random_src_flip / random_dst_flip | True / True |
| random_hsv_power / random_color_power | 0.0 / 0.0 |
| hard_sample_boost | 0.25（进 1.15 / 出 1.05） |
| detail_hf_power | 1.3（全频 L1，权重在遮罩内平均） |
| detail_pre_power | 0.5（detail-only 冻结训练时自动跳过） |
| lr（detail-only 分支） | 7e-4 |
| lr（全模型训练时） | 5e-5（超过 1e-4 易发散，见 4.2） |

### 2.3 问题拆解

DetailHead 面临三个互相独立的问题：

1. 结构/颜色：decoder 本身已经输出正确身份；颜色问题由 SkipFusion color 残差连接解决（另见 SKIP_COLOR_REPORT.md），不属于 detail 头职责。
2. 高频细节：decoder 丢掉的高频纹理，需要有信息源（生成器自由度/先验），还要避免像素回归的平均解。
3. 身份归属：细节应该属于 src 身份（swap）或该图本身（重建），不能来自错误身份的 dst 空间残差；推理时模型只有 dst 输入，src 身份存在于 decoder_src 权重/特征中。

### 2.4 评测指标

在预览图（遮罩内）上计算：

- 残差 RMS：detail 输出相对「增强前」图的像素变化均方根，衡量 detail 头实际改了多少。
- 遮罩内 L1：pred 与干净目标 target 在目标遮罩内的平均绝对误差，衡量重建质量。
- 梯度幅值 gradMag：Sobel 梯度幅值在遮罩内的均值，衡量细节/锐度；与 target 的 gradMag 对比。
- 饱和率：|d| > 0.135（接近 tanh 上限 0.15）的像素占比，检查限幅是否是瓶颈。
- GAN 诊断：real/fake logit、gap（真假差）、gain、dz、|w|、D_grad、maxdW。
- 训练日志：src/dst loss、dssim、mse、mask、gan/d_gan/g_gan、lr、it/s。

---

<a id="sec-3"></a>

## 3. 信息论分析框架

### 3.1 有损信道与条件熵

原图 x 的信息可拆为低频结构（身份、五官、姿态、光照、颜色）与高频细节（毛孔、肤质、胡茬、睫毛）。encoder → inter（128 维）→ decoder 是强有损压缩：

    H(高频细节 | decoder 输出 z) 很大

即 decoder 输出给定时，细节仍高度不确定。分支 B/C/D 使用的是冻结 decoder，因此 z 固定，detail 头只能利用条件特征 + 先验生成细节。

### 3.2 条件期望与感知-失真

对 MSE / L1 / DSSIM 等失真目标，最优预测是条件期望 E[细节 | z]；当细节不确定时，条件期望就是平滑均值。这解释了分支 B：即使网络容量足够，纯回归目标也会收敛到「安全平均解」。

感知-失真 tradeoff（Blau & Michaeli 2018）指出：降低像素失真与提高感知质量存在冲突，GAN/感知目标允许牺牲部分像素级失真换取真实纹理。

### 3.3 GAN 与生成先验

GAN 的判别器把真实数据流形（高细节纹理分布）编码成判别信号，用对抗损失（JS 散度/ f-divergence）把生成分布推向真实纹理分布，避免条件均值。但 GAN 不提供高频结构本身——生成器必须具有可表达高频的自由度/输入（StyleGAN 的 noise inputs、texture seed、VQ 码本等）。

### 3.4 身份侧信息与数据处理不等式

swap 推理时模型只收到 dst 输入图；对 src 身份的真实细节：

    I(src 真实细节 ; dst 输入) ≈ 0

因此不可能从 dst 输入恢复 src 的真实毛孔，只能从模型权重中学到的 src 身份/纹理先验中采样一个合理细节。分支 A 的 Δ_dst 携带的是 dst 身份残差（错误侧信息），因此失败。

### 3.5 我们四个分支对应的理论假设

| 分支 | 理论假设 | 验证结果 |
|---|---|---|
| A 显式 Δ | Δ 提供缺失信息；但 swap 用 Δ_dst 是错误身份侧信息 | 失败（无效果/身份错位） |
| B decoder 特征+FiLM | 条件特征 + 材质先验能补细节 | 失败（输出熵不足，安全平均） |
| C B+GAN | GAN 提供真实纹理先验 | 有效果但不明显（缺高频原料） |
| D C+高频坐标基 | 高频自由度 + GAN 先验 = 细节 | 目前最好 |

---

<a id="sec-4"></a>

## 4. 实验平台、基础设施与关键修复

### 4.1 运行环境与常用接口

- WebUI 服务：D:\MyProject\DeepFaceLab-PyTorch-4.1\app 下 serve.py --webui --port 8760（Python: runtime/unified/python.exe）
- 训练状态：GET http://127.0.0.1:8760/api/train/status
- 模型配置读写：GET/POST http://127.0.0.1:8760/api/models/Skip256Color/config
- 训练启停：POST /api/train/start、/api/train/stop（stop 会保存并退出；发散时要强杀进程避免保存坏权重）
- 预览：GET /api/train/preview?wait=6
- 日志：workspace/.cache/_train_last.log
- 模型目录：workspace/model；备份目录：workspace/model_backups

### 4.2 关键 Bug 与修复记录

| 问题 | 根因 | 修复 |
|---|---|---|
| WinError 5 保存失败（os.replace dat.tmp） | Windows 上并发读目标文件导致 os.replace 被拒绝 | server 的 /api/models/{name}/config 与 /api/train/start 加 _replace_retry（WinError 5/32 重试 40×50ms） |
| 热改 lr 显示成功但日志还是旧 lr | 优化器实际用 lr_cur Parameter（平台期/存档/get_lr 都读它），旧代码只改 opt.lr | Trainer._apply_model_options 同步 lr_cur.fill_(v) 到主/辅助优化器，并清平台期基准 |
| D_src 每次启动被误判 corrupt 并重置 | 健康 D_src 各层 3x3 kernel std 比 =1.95，旧阈值 2.0 误判 | check_weight_scale 阈值 2.0→1.35 |
| 训练 9 小时一次没保存 | D_src corrupt 加载事件触发 ModelBase.save() 闸门（只排除 optimizer 模块），永久拒绝备份 | 存档闸门排除 D_src/GAN/dis 等判别器模块 |
| 全模型 lr 5e-4 或 1.5e-3 发散 | 全模型（含 decoder）对 lr 敏感；加上当时 gan_power=1.0、D lr 同倍放大、残差无上限 | 全模型回 5e-5；detail-only 7e-4；GAN 关闭/护栏；强杀未保存并回滚 |
| GAN 启动时 D lr 跟着 7e-4 | D_src_dst_opt 初建 lr=lr，热改封顶只作用于之后 | init 时 D_code_opt/D_src_dst_opt 的 lr = min(lr, 3e-4) |
| detail-only 低细节幅度 | 无高频自由度的纯低维特征回归 | 见实验 C/D：GAN + 高频纹理种子 |

### 4.3 稳定性护栏（commit aac0e073 等）

- DetailHead FiLM γ/β：0.5 × tanh(raw)，限幅 ±0.5（避免乘性放大）
- DetailHead 残差软限幅：d = 0.15 × tanh(d / 0.15)，最大改动 ±0.15
- G_gan_loss clamp 上限 4（原 20）
- 判别器 lr 封顶 3e-4（热改与 init）
- 全模型训练 lr 5e-5；detail-only lr 7e-4

### 4.4 冻结与随机扭曲规则

- freeze_non_detail=True（-c 分支）：
  - 冻结 encoder / inter / decoder_src / decoder_dst / skip（94 个张量），只训练 detail_src + detail_dst（+ GAN 开启时 D_src）
  - encoder 前向 no_grad；detail_pre_power 监督自动跳过
  - 强制 random_warp_dst=False（即使 random_warp=True，dst 不扭曲，方便观察 dst 效果）
- 分支 A 之后：random_warp=False（src/dst 都不扭曲；因为 Δ 需要 target 与 pre 对齐，否则出现错位高频鬼影）
- random_src_flip / random_dst_flip 保持 True（水平翻转输入与目标同步）

### 4.5 备份与资产

- 解码器冻结基线备份（解冻前）：workspace/model_backups/Skip256Color_decoder_frozen_baseline_20261229-002409/（15 文件 ~1.5GB，含 README）
- 分支 D 最佳备份：workspace/model_backups/Skip256Color_branchD_best_20261229-210251/（15 文件 ~1.5GB，含 README）
- 旧 autobackup / 旧 optimizer .bak 已清理（释放 ~6.4GB）；清理前确认目标路径都在 model 目录内

---

<a id="sec-5"></a>

## 5. 前置实验与能力验证（实验 0a–0f）

### 5.0 时间线总览

1. 小 DetailHead（2,819 参数）+ 高通监督
2. 容量升级 B 方案（48ch 空洞卷积 + FiLM，108,611 参数）
3. 单图过拟合测试（SkipFitTest）
4. 高 lr / GAN 发散 → 稳定性护栏
5. 条件输入 + 原图输入分支 + 恢复全模型训练 → 画面变糊 → 回滚解码器冻结存档
6. 分支 A（显式 Δ：高通 → 去高通）→ 失败
7. 分支 B（decoder 特征 + FiLM，无空间输入）→ 失败
8. 分支 C（B + GAN dims32）→ 有效果但不明显
9. 分支 D（C + 坐标高频纹理种子）→ 目前最好，已停止并备份

### 5.1 实验 0a：小 DetailHead（2,819 参数）

- 结构：c1 Conv3×3(3→16) → act → c2 Conv3×3(16→16) → act → c3 Conv1×1(16→3，零初始化) → clamp(img+d)
- 参数：448 + 2,320 + 51 = 2,819；detail_src + detail_dst 共 5,638
- 监督：高频 L1（detail_hf_power=1.0，高通 9×9）+ detail_pre_power=0.5
- 结果：detail 残差 RMS 仅 0.0025–0.0043，低频占比 1%（高通下），HF L1 几乎不降 → 细节很弱
- 去掉高通改全频后：delta RMS ~0.0054–0.0069，低频占比 36–55%，仍偏弱

### 5.2 实验 0b：容量升级（B 方案）

- 结构：
  - 局部：48 通道 3×3 卷积栈 c1(3→48) → c2(48→48) → c3(48→48,d=2) → c4(48→48,d=4) → c5(48→48) → c6(48→24) → c7(24→3, 零初始化)，RF≈21×21
  - 全局：材质码 mat(1→64) + gproj(48→64) → film1(64→64) → film2(64→96) → γ/β FiLM
- 参数：单头 108,611；detail_src + detail_dst 共 217,222
- 结果：detail-only（lr 7e-4）跑约 2,000 步后 delta RMS 0.006–0.008，仍不够明显；单图测试见 0c

### 5.3 实验 0c：单图过拟合测试（SkipFitTest）

- 目的：验证 DetailHead 是否有拟合能力（若单图都过拟合不了则是没能力）
- 设置：复制模型为 SkipFitTest；src 与 dst 均只放 workspace/haixiu7/00036.jpg；batch=4；lr=7e-4；detail_hf_power=1.3；GAN 关闭；初始版本 random_src_flip/random_dst_flip=True（后关掉）
- 结果（约 5,000 步，7–8 it/s）：
  - src loss 0.27 → 0.18（冻结 mask 分支固定占 ~0.09）
  - 遮罩内 L1：0.025–0.030 → 0.014–0.019（降 35–45%）
  - |err|>0.1 像素比例：2.7–4.5% → 0.9–1.6%
  - detail 残差 RMS：0.006 → 0.014–0.019（2.5–3 倍）
  - |d|>0.135 饱和像素仅 0.1–0.3% → tanh ±0.15 不是瓶颈
  - 关闭翻转后 loss 从 0.23→0.18，但停在遮罩内 L1≈0.015 未到 0
  - 剩余误差在 detail 活跃区域（12000 px 内 pre 0.0255→post 0.0188），非 mask 门控区（仅 750 px）
- 结论：有拟合能力（能大胆改），但非完美背诵；主训练细节弱更多是泛化/平均解/高频原料问题，不是纯参数容量问题

### 5.4 实验 0d：高 lr / GAN 发散与稳定性护栏

- 背景：DetailHead 为 108k 参数时把 lr 从 5e-4 提到 1.5e-3（×3），同时 detail_hf_power 1.0→2.0；当时 gan_power 实际=1.0（不是 0.1）
- 现象：约 80 步后 src loss 0.27→2.8，dssim 1.4，mse 0.6，g_gan 从 1.39 冲到 300；D 快速获胜形成正反馈
- 处理：强杀训练进程（不保存，避免坏权重覆盖好存档）；恢复 lr=5e-4、detail_hf=1.0，回滚 195,396 存档
- 复盘：GAN 项在 gan_power=1.0 × clamp20 下最大贡献可达 20，远大于重建 loss 0.25；生成器被推爆。后续加 4.3 护栏，GAN 关闭或小权重
- 另一次：恢复全模型训练后 lr 被设成 5e-4（5e-5 的 10 倍），约 80 步 src 3.0/dssim 1.4/mse 0.6；同样强杀并回滚，全模型回到 lr 5e-5

### 5.5 实验 0e：条件输入 + 原图输入分支 + 解冻 decoder 事故

- 第一阶段：DetailHead 输入增加 decoder 特征（256→16 1×1） + 预测遮罩（1）+ CoordConv x/y（2）；单头 120,931 参数
- 第二阶段：再增加原始输入图 3 通道（cond_img）→ 单头 122,227，总可训练 244,454
- 事故：按需求恢复全模型训练（freeze_non_detail=False，lr=5e-5，decoder 解冻）后，人脸变糊；随后从 autobackup/02（iter 205,162，12-28 23:44，解冻前状态）恢复 encoder/inter/decoder_src/decoder_dst/skip 权重，detail 头与 optimizer 保留（结构不兼容的旧 detail 头不用），恢复为 decoder 冻结
- 观察与结论：
  - dst 不扭曲时：DetailHead 把原图 cond_img 直接照抄 → 增强后≈原图（纯复制）
  - swap 时：把 dst 输入特征错位贴到 src 脸 → 既非 src 也非 dst 的噪声/轮廓
  - 结论：不能用原图作为空间输入（恒等复制捷径）；后续 A/B/C/D 基于该认识

### 5.6 实验 0f：dst 侧关闭随机扭曲

- 用户要求：冻结全部 decoder 时 dst 不做随机扭曲，否则看不到效果
- 实现：freeze_non_detail（-c）时 random_warp_dst=False（src 保持可选扭曲）；启动日志 [FREEZE] 只训练后处理：dst 侧随机扭曲已关闭（src 仍随机扭曲）
- 效果：dst loss 从 0.6–0.8 降到 0.31–0.39（同配置其他项），便于观察 dst 预览/合成
- 分支 A 之后进一步 random_warp=False（src 也不要扭曲，因 Δ 需要对齐）

---

<a id="sec-6"></a>

## 6. 正式分支实验（实验 A / B / C / D / E / F / G / H）

<a id="exp-a"></a>

### 实验 A：显式残差 Δ（高通 → 去高通）

#### A.1 假设

让 DetailHead 输入 AE 丢失的差异 Δ = target − decoder 原始输出（pre）；换脸时用 dst 分支的 Δ_dst 应用到 decoder_src 的 swap 输出上——因为 Δ_dst 与 swap 同姿态，理论上对齐。

#### A.2 实现

- 新增 Model_pytorch._detail_delta(target, pre, mask=None)：
  - 初始版：Δ_hp = Δ − AvgPool_9×9(Δ)，再乘预测遮罩（去低频颜色/亮度，只传细节）
  - 后续版：去掉高通，直接 Δ = target − pre（全频，颜色也允许）
- DetailHead 的 cond_img（3ch）槽从原图改为 Δ；形状不变（25ch，122,227 参数/头）
- 接线：
  - src 重建：Δ_src = target_src − pred_src_src_pre
  - dst 重建：Δ_dst = target_dst − pred_dst_dst_pre
  - swap / no_code_grad / AE_merge：统一用 dst 分支 Δ_dst
  - train / split / XLA / AE_view / onGetPreview 全部传 target_src/target_dst；AE_merge 用 warped_dst 与 decoder_dst 输出算 Δ_dst
- 配置：freeze_non_detail=True（decoder 冻结）、random_warp 先 True 后 False、lr=7e-4、detail_hf_power=1.3、GAN 关闭、detail 头/optimizer 重置为零初始化
- 提交：2fd71c24（Δ_hp 版）、cbf7adc8（去高通版）

#### A.3 运行过程

- A-HP 初版：iter ~212k→212,701（warp 开）；发现 twist 让 Δ 出现错位高频鬼影，用户确认不需要扭曲 → 关 warp 并重置（iter 212,774）
- A-HP 无扭曲：iter 212,774 → 214,476；然后去掉高通、重置跑全频 Δ：iter 214,542 → 217,667（约 3,100 步，4.7 it/s）
- 停止时：loss src≈0.21 / dst≈0.36 左右（训练正常）

#### A.4 分析数据

- Δ 频率构成（iter≈213,313，遮罩内）：
  - SS：|Δ| L1=0.0317，HP9 部分 0.0149，LP 部分 0.0248（低频占 78%），mean RGB shift=0.043
  - DD：|Δ| L1=0.0447，HP9 0.0191，LP 0.0353（低频占 79%），mean RGB shift=0.016
- 说明 Δ 大量是低频颜色/亮度误差；但高通只改频率，不改变身份归属（HP(Δ_dst) 仍是 dst 细节）

#### A.5 结果与结论

- 用户观察：没啥效果（即使全频 Δ 也无效；HP 版本更不用说）
- 判定：失败。原因：swap 用 Δ_dst 是 dst 身份细节（错误侧信息）+ 与 src 脸型/表情错位；Δ_src 又在 src 姿态无法直接空间加到 dst 姿态 swap 上
- 复盘：若只需要 dst 身份细节，可直接采用 dst 残差；但需求是 src 身份细节，方向本身不成立（与论文身份/换脸一致性结论一致）

---

<a id="exp-b"></a>

### 实验 B：仅 decoder 特征 + 材质 FiLM（无空间 Δ/原图）

#### B.1 假设

分支 A 证明不能依赖 dst 空间残差；那么让 DetailHead 只看 decoder 特征（含身份/姿态/光照语义）+ 可学习材质 FiLM，从 src 侧表示生成细节，是否可行？

#### B.2 实现与配置

- 新增配置 detail_cond（启动日志 [DETAIL] 条件模式 detail_cond=...）
  - delta = 分支 A 的 Δ 输入
  - none = _detail_delta 返回 None（DetailHead cond_img 为 0 通道，不接收任何空间来源）
- 分支 B 设 detail_cond='none'；输入保留：pred 预测图（3）+ 预测遮罩（1）+ CoordConv x/y（2）+ decoder 特征（16ch 1×1 压缩）
- 训练：freeze_non_detail=True（decoder 全冻结）、random_warp=False、lr=7e-4、detail_hf_power=1.3、GAN 关闭
- 重置 detail 头与 optimizer；提交 c2d83a04（含实验笔记）

#### B.3 运行与观测

- 训练 iter 217,741 → 327,353（约 110k 步，4.9 it/s 左右，用户观察了很久）
- 停止时 loss_src≈0.2379 / loss_dst≈0.6476（纯像素回归，训练正常但没细节收益）
- 没有保存 B 的精确残差图数值，但用户观察：不太行/没啥效果
- 理论解释：无 GAN，MSE/L1/DSSIM 最优 = 条件期望（安全平均）；decoder 特征 + 单材质 FiLM 不含高频自由度，输出熵低，无法生成可见纹理

#### B.4 结论

- 判定：失败。证明「仅靠 decoder 低维特征 + 材质码 + 像素回归」无法产生明显细节
- 启发：需要 GAN 改变目标（分支 C），以及高频原料（分支 D）

---

<a id="exp-c"></a>

### 实验 C：实验 B + 护栏版 GAN（dims 32）

#### C.1 假设

GAN 判别器作为数据集纹理流形的先验，用对抗损失把输出从条件均值拉向真实纹理分布，可能解决 B 的安全平均。

#### C.2 实现与配置

- 结构不变（detail_cond='none'，无空间来源）
- 开启 GAN：
  - gan_power=0.1
  - gan_patch_size=16，gan_dims=32（D_src 容量比之前 dims16 大 4 倍；新建 GAN.pth/GAN_opt.pth）
  - 护栏：残差 tanh ±0.15、FiLM ±0.5、G_gan clamp 4
  - 新增 D 优化器初建 lr 封顶：D_code_opt / D_src_dst_opt 初始化 lr = min(lr, 3e-4)（commit 7b0f5bdb）；日志 [GAN-D] ... lr=3.00e-04
  - 其余：decoder 冻结、random_warp=False、lr=7e-4、detail_hf_power=1.3、detail 头/optimizer 全新零初始化
- 提交：7b0f5bdb

#### C.3 运行与观测

- 训练 iter 327,400 → 412,405（约 85k 步；约 6 小时，3.96 it/s）
- 训练日志（停止前）：
  - loss src≈0.263 / dst≈0.589
  - d_gan≈1.29，g_gan≈1.6–1.67
- GAN 诊断（iter≈412,050–412,200）：
  - real≈+0.1~0.17，fake≈−0.08~−0.18，gap≈+0.24~0.28
  - dz≈0.28~0.36，gain≈0.54~0.78，|w|=137
  - D 有梯度、maxdW≈8e-4~1.1e-3，lr=3e-4
  - → 判别器确实学到了区分能力（比 C 之前弱 D 的 gain 0.004 强很多）
- Detail 实测（iter 412,281）：
  - 残差 RMS：SS 0.0067 / DD 0.0096 / SD 0.0070
  - 遮罩内 L1：SS 0.0247→0.0248（几乎没降）；DD 0.0448→0.0428；SD 0.0700→0.0685
  - 梯度幅值（遮罩内）：SS pre 0.1168→post 0.1184（target 0.1375）；DD 0.1208→0.1180（target 0.1766）；SD 0.1022→0.1025（target 0.1766）
  - |d|>0.135 饱和：0.00%（tanh 限幅不是瓶颈）

#### C.4 结论与复盘

- 用户观察：有效果，但仍旧不明显
- 判定：GAN 方向有效；但瓶颈是 DetailHead 缺高频原料/自由度：生成器只从低维特征+卷积生成，“GAN 想推也推不出足够高频”
- 启发：下一分支 D 给生成器加显式高频纹理种子

---

<a id="exp-d"></a>

### 实验 D：实验 C + 高频坐标纹理种子（当前最好）

#### D.1 假设

给 DetailHead 提供显式高频函数基（结构先验），让它有高频自由度；GAN 负责用真实纹理分布去筛选/塑形这些高频系数；重建损失负责结构/身份锚定。

#### D.2 结构改动

- DetailHead 新增 tex_proj: Conv1×1(16→48)
- 在 forward 的 FiLM 之后，构造 8 对坐标 sin/cos 基（固定频率）：
  - 频率对：(3,0), (0,3), (7,5), (5,7), (13,9), (9,13), (23,17), (17,23)
  - 每个频率生成 sin(π(fx·x + fy·y)) 与 cos(...) → 16 通道
  - x = x + 0.1 × tex_proj(tex_seed)，随后 c6(48→24) → act → c7(24→3) → d = 0.15×tanh(d/0.15) → clamp(img+d)
- 参数：tex_proj 16×48+48=816 参数/头；单头从 122,227 → 123,043；双头可训练 246,086
- 关键初始化：tex_proj 零初始化（加入 on_build 的 zero 列表）+ 0.1 缩放，起点恒等，避免随机纹理一步打满 tanh 限幅

#### D.3 配置

- detail_cond='none'（无 Δ/原图空间输入）
- freeze_non_detail=True（decoder 全冻结）、random_warp=False、lr=7e-4、detail_hf_power=1.3
- GAN：gan_power=0.05、gan_patch_size=16、gan_dims=32、全新 D_src/GAN_opt、detail 头/optimizer 全新零初始化（0.1 缩放 + 零初始化的 tex_proj）
- 提交：c9e2ff98

#### D.4 失败尝试与修复（重要记录）

1. 第一次尝试：保留已训练强 D（|w|=137）搭配新初始化的 DetailHead 头
   - 现象：D 太强（gap≈5–6，G_gan 冲 22–26，超过 clamp 4），src loss 0.5–0.6，mse 0.05（画面崩）
   - 处理：强杀未保存；删除新 detail/GAN 文件
2. 第二次尝试：重置 D 全新、但 tex_proj 随机初始化且 1.0 未缩放
   - 现象：~几十步内 detail 残差打满 → mse 0.052、dssim 0.21、src 0.52（同样崩）
   - 根因：随机 tex_proj 输出叠加到特征上，c7 快速饱和到 tanh 上限，梯度消失
   - 修复：tex_proj 零初始化 + 0.1 缩放；重新从零开始
3. 第三次（最终）：全新 D + detail 头 + tex_proj 零初始化 + gan_power=0.05
   - 75s 稳定性：src≈0.29–0.32，mse≈0.0037–0.0041（正常），D gap 从 0 缓慢增长（0→0.003），3.5 it/s
   - 后续稳定训练至停止

#### D.5 运行与结果

- 训练 iter 约 412,646 → 526,313（约 113.7k 步；约 8 小时，约 3.9 it/s）
- 停止时 loss：src≈0.2633 / dst≈0.5886，训练正常
- 用户观察：目前效果较好的一个（四个分支中最好）
- 备份：workspace/model_backups/Skip256Color_branchD_best_20261229-210251/（15 文件 ~1.5GB，含 README）
- 停止时间：2026-12-29 21:02；已 graceful stop 保存退出

#### D.6 结论与复盘

- 判定：目前最佳。高频坐标基 + GAN 的组合有效
- 有效机制：
  - decoder 特征提供低频结构/身份/姿态定位
  - 坐标高频基为生成器提供高频自由度（纹理原料）
  - GAN 判别器提供真实纹理先验，推动细节纹理真实感
- 仍有提升空间：基是固定且全图共享、无随机 latent（纹理多样性有限）；下一步可加随机噪声/材质码本（见第 11 章）

<a id="exp-e"></a>

### 实验 E：实验 D + K=8 材质码本（进行中）

#### E.1 假设

分支 D 的全局材质码只有一个（mat 1→64），纹理形态仍然单一；用 K 个可学习材质原型 + 选择器（软混合/VQ 思路）给 DetailHead 提供多材质选择，增加输出表达与纹理多样性；GAN 继续负责真实感塑形。

#### E.2 结构改动

- DetailHead 全局材质分支：
  - mat: Conv1×1(1 → 64×K)，K=8 → 8 个 64 维材质原型
  - sel: Conv1×1(48 → K) 作用于全局池化特征 _g → softmax 权重 w [B,K,1,1]
  - code = Σ_k w_k · mat_k + gproj(_g)，再进 film1/film2（FiLM 限幅 ±0.5 不变）
- 与 D 相同的 48ch 空洞卷积、FiLM、16ch sin/cos 坐标纹理种子（tex_proj 零初始化 + 0.1 缩放）、残差 tanh ±0.15
- 参数：单头 123,043 → 124,331（+1,288：mat +896、sel +392）；detail_src + detail_dst 可训练 248,662
- 说明：目前是 soft mixture 材质选择（非硬 VQ + commitment loss）；若选择器塌缩可后续加 entropy/load-balance 或硬 VQ

#### E.3 配置（与 D 完全一致，仅换材质分支 + 全新初始化）

- detail_cond='none'（无 Δ/原图空间输入）
- freeze_non_detail=True（decoder 全冻结）、random_warp=False
- lr=7e-4、detail_hf_power=1.3
- GAN：gan_power=0.05、gan_patch_size=16、gan_dims=32、全新 D_src/GAN_opt
- detail 头/optimizer 全新零初始化（mat/sel 随机初始化，film2/c7/tex_proj 零初始化）

#### E.4 启动与稳定性

- 启动日志确认：
  - [DETAIL] detail_cond=none
  - [FREEZE] 只训练 DetailHead：冻结 94 个张量，可训练参数 ≈ 248662
  - detail_src / detail_dst 参数量 124,331，状态 只训练
  - [GAN] D_src 构建 patch=16 dims=32（全新 D，|w|=29.9 → 30.4）
- 启动 75s：src≈0.24–0.26 / dst≈0.53–0.61，mse≈0.0033–0.0040（正常），D gap≈0.001–0.004（从头 co-train），4.39 it/s
- 当前状态：iter ≈ 526,529，训练中（待观察）

#### E.5 结果（暂停）

- 用户观察（iter ≈ 531,095）：**有点细节，但可能还需要迭代**。
- 已按用户要求暂停（graceful stop 保存）；备份：workspace/model_backups/Skip256Color_branchE_paused_20261229-215228/（15 文件 ~1.56GB，含 README）。
- 停止时 loss：src≈0.243 / dst≈0.598，3.4 it/s；D 保持共同训练。
- 下一步（用户提出）：暂停细节增强，优先做「融合模块」——把 dst 输入图与 decoder 输出人脸融合成完整图像（重点解决遮罩外区域与脸型边缘过渡）。

<a id="exp-f"></a>

### 实验 F：遮罩融合模块 FusionHead（进行中）

#### F.1 假设与目标

现有合成是固定公式 out = mask*pred + (1-mask)*dst，脸型边缘的 halo/接缝/色差来自这里。新增可学习的融合模块：

- 训练时：模块负责把遮罩外区域（输入图）与 decoder 输出人脸融合，得到完整人脸图；
- 重点解决脸型边缘/遮罩边界的融合（精修 alpha + 边界颜色修正）；
- 训练开启随机扭曲：输入图（warped）≠ 干净 target，防止融合模块直接照抄输入（复制捷径）；同时与细节增强隔离：冻结 decoder 与 DetailHead，只训练 FusionHead。

#### F.2 结构

新增 FusionHead（每个分支独立：fusion_src / fusion_dst；LIAE 为 fusion_head）：

- 输入（26 通道）：pred(3) + input_img(3) + mask(1) + band(1) + CoordConv x/y(2) + decoder feat(16，经 cf 1×1 256→16)
- 边界带：band = dilate(mask) - erode(mask)（max_pool2d k=9 近似）
- 网络：f1 26→32 3×3 → act → f2 32→32 3×3 → act → f3 32→16 3×3 → act → f4 16→4 1×1（零初始化）
- 输出（v3：遮罩外允许特定学习；遮罩内禁止拷贝输入图）：
  - m_ref = clamp(mask + tanh(alpha_raw), 0, 1)（全局 mask 精修，可向外扩张/收缩）
  - outside = 1 − mask
  - mix = clamp(tanh(mix_raw), 0, 1) × outside（遮罩内 mix=0，禁止从输入图拷贝）
  - rgb_delta = 0.15 × tanh(rgb_raw) × outside（融合残差只在遮罩外/边缘生效）
  - pred_out = clamp(pred*(1−mix) + input_img*mix + rgb_delta, 0, 1)
  - 遮罩内（m≈1）：pred_out == pred（解码器输出原样，绝不拷贝输入）
  - 返回 (pred_out, m_ref)；外部 merger：m_ref*pred_out + (1−m_ref)*dst
  - 遮罩外 m_ref=0 = 原图（搬过来）；m_ref>0 的外区 = 原图 + 融合尝试（mix 搬原图进 pred_out，rgb 修边/隐藏 dst 脸）
- 训练/预览输入规则（用户补充）：
  - **训练时 src 和 dst 都随机扭曲**（random_warp=True，random_warp_dst 也 True）；fusion_src 学 src 分支、fusion_dst 学 dst 分支，两边都有 decoder 输出可练融合
  - **预览时 dst 传未扭曲的干净 dst**（disp_dst；与 merge/实际输入一致），便于看到 pred 真实融合效果；展示行「原始输入」的 WD 列也用同一未扭曲 dst
  - 代码：onGetPreview 中 _pv_dst = disp_dst（-c 分支）传给 AE_view；WS 仍是 warped_src、S/D 仍是干净目标
- 零初始化 f4（5 输出）→ 起点 pred_out = pred、m_ref = mask（等价原 mask 融合）
- 参数（v2）：每头 25,589（cf 4,112 + f1 7,520 + f2 9,248 + f3 4,624 + f4 85）；fusion_src + fusion_dst 共 51,178

#### F.3 接线与损失

- _forward_df / _forward_df_src_only / _forward_dst_only / _forward_liae：
  - 对 src_src、dst_dst、swap、no_code_grad 分别调用 _fusion_apply(head, pred, input_img, mask, feat)；
  - fw 中保存 input_src / input_dst；返回的 pred_* 与 pred_*m 已是融合修正后的结果（供重建/遮罩损失/预览/merge 使用）
- AE_merge：swap 输出经 fusion_src / fusion_head 处理，返回修正后的 pred 与 mask（外部 merger 用 m_ref 与 dst 原图融合，等价得到完整融合图）
- _forward_no_detail：临时摘掉 fusion 模块（「增强前」预览保持 decoder 原始输出）
- 新增 _fusion_composite_loss：
  - fused = pred × m_ref + input × (1 − m_ref)
  - tgt_full = target × target_mask + input × (1 − target_mask)
  - 权重 w = 1 + 3 × band(target_mask)（边界带 ×4 权重）
  - L1 逐样本返回，乘以 fusion_power 加入 src_loss / dst_loss（_recon_losses 与 _dst_only_losses 都接入，兼容 split path）

#### F.4 配置

- freeze_non_detail = False，freeze_fusion_only = True（冻结 encoder/inter/decoder/skip/DetailHead 共 150 个张量，只训练 fusion_src + fusion_dst = 51,144 参数）
- random_warp = True（src/dst 都扭曲，防止照抄输入；不触发 freeze_non_detail 的 dst 不扭曲规则）
- detail_cond = none（DetailHead 冻结，仅沿用其当前权重）
- lr = 5e-4、detail_hf_power = 1.3、fusion_power = 1.0、gan_power = 0（细节/GAN 暂停）
- 保留 decoder/detail 权重；删除旧 src_dst_opt.pth（参数表新增 fusion 权重，优化器重置）；fusion pth 缺失正常初始化

#### F.5 启动与状态

- 启动日志确认：
  - fusion_src / fusion_dst：还没有存档，从随机初始化开始
  - [FREEZE] 只训练 FusionHead：冻结 150 个张量，可训练参数 ≈ 51144（fusion）
  - fusion_src / fusion_dst 参数量 25,572，状态 只训练
  - random_warp=True
- 初版（band 内修正、遮罩外硬拷贝）跑到 iter≈532,545 后按用户反馈修正为 v2：
  - 用户指出：遮罩外可以照搬，但外面区域也要有特定学习；若全硬拷贝，脸型融合不好甚至露出 dst 脸；希望外面能看到「原图搬过来的东西 + 融合模块尝试融合的图」
- v2 重启（iter≈532,634）：用户指出「遮罩内不能拷贝输入图」→ 修正为 v3
- v3 重启（iter≈533,060）：
  - 改动：mix 与 rgb_delta 都乘 (1−mask)（只在遮罩外生效）；遮罩内 pred_out = pred（不拷贝）
  - fusion 头与 optimizer 重置；日志：冻结 150 张量，可训练参数 ≈ 51178（fusion）；fusion_src/dst 25,589；random_warp=True
  - 首轮：src≈0.54–0.67 / dst≈0.77–0.95（随机扭曲下正常），5.03 it/s
  - 预览接口已验证正常
- 结果：进行中，待观察

<a id="exp-g"></a>

### 实验 G：FlowFusion — 用预测 mask 边界 + 空间扭曲对齐 input 外区（已移除回退）

#### G.1 假设与目标

FusionHead v3 只能学 alpha/mix/rgb 像素级融合，无法修正输入图像与 pred 人脸之间的几何错位/脸型轮廓差异。用户提出：

- 用模型自己预测的遮罩边界（pred 的 mask）作锚点
- 对 input 的遮罩外区域做图像扭曲（flow / spatial warp），强制贴合 pred 遮罩边界
- 目标仍然是干净原图（不再把 input 当 outside 目标），仍开启随机扭曲
- 遮罩内不拷贝（pred_out == pred），遮罩外允许 warp + mix + rgb 融合尝试

#### G.2 结构改动（FusionHead v4）

在 FusionHead v3 基础上新增 FlowHead：

- flow 分支：对 f3 的 16ch 特征做 1/8 平均池化（256→32×32）→ flow1 16→16 3×3 → act → flow2 16→2 3×3（零初始化）→ bilinear 上采样回 H×W → flow_px = 24 × tanh(...)（最大 ±24px）
- grid_sample：base_grid（-1..1, align_corners=True）+ 归一化 flow 位移；padding_mode=border，bilinear
- input_aligned = grid_sample(input_img, grid)
- pred_out 公式（v3 基础上换 input_aligned）：
  - m_ref = clamp(m + tanh(alpha_raw), 0, 1)
  - outside = 1 − m
  - mix = clamp(tanh(mix_raw), 0, 1) × outside（遮罩内 mix=0，禁止拷贝）
  - rgb_delta = 0.15 × tanh(rgb_raw) × outside
  - pred_out = clamp(pred×(1−mix) + input_aligned×mix + rgb_delta, 0, 1)
  - 返回 (pred_out, m_ref, flow_px)
- 零初始化 f4 与 flow2 → 起点 pred_out=pred、m_ref=m、flow=0（恒等）
- 参数：在 v3 25,589/头基础上 + flow1 2,320 + flow2 290 = 28,199/头；fusion_src + fusion_dst 共 56,398

#### G.3 损失与正则

- fusion composite loss 目标改为完整干净原图 target（之前 F 是 target*target_mask + input*(1-target_mask)）：
  - fused = pred_out × m_ref + input_img × (1 − m_ref)（外部 merger 同样公式）
  - tgt_full = target（全图，含背景/头发）
  - 边界带权重 w = 1 + 3 × band(target_mask)
  - L1 逐样本
- flow 正则 _fusion_flow_reg_loss：
  - 相邻像素 flow 差 L1（x/y 两个方向，平滑项）+ 0.001 × flow² 幅度项
  - 乘 fusion_flow_power = 0.1 加入 src_loss / dst_loss（_recon_losses 与 _dst_only_losses 都接入）
- 由于 target 为干净原图、训练 input 随机扭曲：flow/mix/alpha 必须把跑偏的输入遮罩外区域扭到贴合 pred mask 边界并复原原图；遮罩内 pred 不动
- fw 保存 flow_src / flow_dst（_fusion_apply 通过 _fusion_flow_cache 取回），兼容 split path

#### G.4 配置

- freeze_fusion_only=True（冻结 decoder/DetailHead 等 150 个张量，只训 fusion 56,398 参数）
- random_warp=True（src/dst 都扭曲）
- detail_cond=none（DetailHead 冻结沿用 E）
- lr=5e-4、detail_hf_power=1.3、fusion_power=1.0、fusion_flow_power=0.1、gan_power=0
- 训练输入 warped；预览输入 dst 用未扭曲 disp_dst（已验证 WD==D）
- 重置 fusion 头（新结构）与 optimizer；decoder/detail 权重保留

#### G.5 启动与状态

- 启动日志：
  - [FREEZE] 只训练 FusionHead：冻结 150 个张量，可训练参数 ≈ 56398（fusion）
  - fusion_src / fusion_dst 参数量 28,199，状态 只训练；fusion_flow_power=0.1
  - random_warp=True
- 首轮（iter≈536,813）：src≈0.38–0.97 / dst≈0.58–0.83（随机扭曲下正常），4.39 it/s
- 预览接口已验证正常（5 张 sheet）
- 结果：已停止并回退（见下方回退记录）

#### G.6 回退记录（当前状态）

- 观察：预览「遮罩下」src 重建的人脸边缘出现一圈 halo/边缘环
- 原因：FusionHead v3/v4 的 m_ref 全局 alpha 精修（向外扩张 mask）+ 遮罩外 mix/flow/rgb 融合结果，被预览/外部 merger 使用 m_ref × pred_out 显示；属于融合实验引入的边缘影响，不是 DetailHead 改动
- 用户决定：去掉这圈边缘影响 → 停止实验 G，移除 F/G 代码与融合权重，恢复干净的 E 版本
- 已执行：
  - 停止 G 训练（iter≈538,742 保存退出）
  - 代码回退：DeepFakeArchi.py / Model_pytorch.py 恢复到 6a217955（F 之前），移除 FusionHead/flow/freeze_fusion_only/fusion loss 等全部 F/G 代码；预览 dst 规则也恢复为原始逻辑
  - 模型恢复：从备份 workspace/model_backups/Skip256Color_branchE_paused_20261229-215228/ 恢复至 workspace/model/（iter=531,099，lr=7e-4，freeze_non_detail=True，random_warp=False，detail_cond=none，gan_power=0.05，gan_dims=32，detail_hf_power=1.3）
  - 删除主目录的 fusion_src/fusion_dst pth；data.dat 无 freeze_fusion_only/fusion_power
  - 当前训练停止，模型状态 = 干净的实验 E（DetailHead K=8 材质码本，decoder 冻结）

<a id="exp-h"></a>

### 实验 H：FlowFusion 干净版 — 固定 mask + 低分辨率 flow 扭曲 input 外区（H2 进行中）

#### H.1 目标

按用户要求重新做「用 pred mask 边界把 input 遮罩外区域扭曲回去匹配」的算法，同时避免 G 的边缘 halo：

- **mask 固定为原始 decoder 预测 mask m**：不预测 alpha、不扩张/收缩 mask（没有 m_ref）
- **遮罩内 pred 原样保留**（不拷贝输入、不做 mix/rgb 修正）
- FlowHead 只学低分辨率 flow，扭曲 input 遮罩外区域，贴合 pred 边界/干净原图
- 目标仍然是干净原图（全图），训练时 src/dst 都随机扭曲，预览 dst 传未扭曲 dst
- 「遮罩下」预览使用融合前 inner DetailHead 输出 × 原始 mask，保证边缘干净不显示融合 halo；融合后的完整图显示在「原图预览 / 原始输入 / 合并预览」

#### H.2 结构（FusionHead 干净版 v5）

- 无 f4/alpha/mix/rgb；网络只保留：
  - cf 256→16 1×1 + f1 26→32 3×3 + f2 32→32 3×3 + f3 32→16 3×3
  - flow1 16→16 3×3 + flow2 16→2 3×3（零初始化）
  - 1/8 平均池化（256→32×32）→ flow1 → act → flow2 → bilinear 上采样 → flow_px = 24 × tanh(...)
  - grid_sample：base_grid(-1..1, align_corners=True) + 归一化 flow；padding_mode=border，bilinear
  - **fused_full = clamp(m × pred + (1 − m) × input_aligned, 0, 1)**
    - 遮罩内 m≈1 → pred（不拷贝）
    - 遮罩外 → 扭曲对齐后的 input
- 返回 (fused_full, m, flow_px)；m 原样返回（不产生 mask 环）
- 参数：每头 28,114（cf 4,112 + f1 7,520 + f2 9,248 + f3 4,624 + flow1 2,320 + flow2 290）；fusion_src + fusion_dst 共 **56,228**

#### H.3 损失 / 训练

- fusion composite loss：fused_full 对完整干净原图 target 全图 L1，边界带权重 w = 1 + 3 × band(target_mask)
- flow 正则：相邻 flow 差 L1（x/y 平滑）+ 0.001 × flow²，乘 fusion_flow_power=0.1 加入 src/dst loss
- fw 保存 inner（融合前 DetailHead 输出）、input_src/input_dst、flow_src/flow_dst；兼容 split path
- 配置：freeze_fusion_only=True（冻结 150 个张量，只训 fusion 56,228）、random_warp=True（src/dst 都扭曲）、detail_cond=none、lr=5e-4、detail_hf_power=1.3、fusion_power=1.0、fusion_flow_power=0.1、gan_power=0
- 预览：dst 用未扭曲 disp_dst；src 仍训练输入；「遮罩下」用 inner × 原始 mask；WD 列用未扭曲 dst
- 先停止实验 E（iter≈532,118 保存退出，E 权重/备份保留）；删除旧 optimizer，fusion 头全新初始化

#### H.1b 第一轮诊断（H v1，iter≈534,141）

- 预览统计显示 flow 已动（flow2 权重 absmean≈0.097）但只是全局小形变：
  - 远离脸 >16px：|SS−WS|≈0.006–0.017；边界带 4–16px：≈0.008–0.018（没有集中在边界）
  - 对目标原图误差 Δ(|SS−S|−|WS−S|) 远离脸约 −0.008~+0.001、边界带好坏掺半（s0 +0.008、s3 +0.003）
- 根因：H v1 只用了全图 L1 目标，没有 input 侧遮罩监督 → flow 不知道 input 的人脸/目标区在哪，只能学全背景全局小形变；无法把背景扭到 pred 边界，也藏不住 dst 脸

#### H.2 修正（H2：input mask 显式对齐 pred mask 边界）

- 新增 **input 侧遮罩监督**：
  - 生成器为 src/dst 额外输出与输入图共享同一份 warp_params 的「已扭曲输入遮罩」（FACE_MASK, warp=random_warp / random_warp_dst, transform=True），索引 _src_inmask_idx / _dst_inmask_idx（clean 项后+1）
  - train_one_step / split / forward / AE_view 全链路传递 in_srcm / in_dstm
  - FusionHead forward 增加 input_mask 参数：用同一个 flow grid 做 grid_sample 得到 inmask_aligned，返回 (fused, m, flow, inmask_aligned)
  - 新增 _fusion_mask_align_loss：warped input mask 对齐 pred mask（边界带 ×4 加权 L1），fusion_mask_power=2.0，加入 src_loss / dst_loss
  - swap/merge：AE_merge 用 decoder_dst 预测的 dst mask（pred_dst_dstm）作为 input_mask，对齐 swap pred mask（pred_src_dstm）；预览 src 用 warped src mask，dst/swap 用干净 target_dstm（因为预览 dst 输入是未扭曲 disp_dst）
- 这样 flow 会显式把 input 的人脸区域（含 dst 脸）扭曲/压到 pred mask 覆盖下，遮罩外显示扭曲后的背景，避免 dst 人脸露在外面
- H2 配置：fusion_mask_power=2.0，其余同 H v1（fusion_power=1.0、fusion_flow_power=0.1、lr=5e-4、freeze_fusion_only、random_warp src/dst、gan=0）
- H2 重启：停止 H v1（iter≈535,150 保存退出），删除 fusion pth / optimizer，从头初始化 fusion；启动日志确认 fusion_src/dst 28,114、冻结 150 张量、可训练 56,228、fusion_mask_power=2.0；iter≈535,251，4.56 it/s；预览正常
- 状态：进行中，待观察

#### H.4 启动与状态

- 启动日志：
  - [FREEZE] 只训练 FusionHead：冻结 150 个张量，可训练参数 ≈ 56228（fusion）
  - fusion_src / fusion_dst 参数量 28,114，状态 只训练；fusion_flow_power=0.1
  - random_warp=True
- 首轮（iter≈532,222）：src≈0.45–0.71 / dst≈0.82–1.13（随机扭曲下正常），4.45 it/s
- 预览接口正常（原图预览/遮罩下/原始输入/合并预览/增强前）
- 结果：进行中，待观察

---

<a id="sec-7"></a>

## 7. 实验横向对比总表

| 项目 | 实验 A（Δ） | 实验 B（无空间无 GAN） | 实验 C（B + GAN） | 实验 D（C + 纹理种子） | 实验 E（D + 材质码本） | 实验 F（FusionHead） |
|---|---|---|---|---|---|---|
| DetailHead 输入 | pred + Δ + mask + coord + feat | pred + mask + coord + feat | 同 B | 同 B + 16ch sin/cos 纹理基 | 同 D + K=8 材质码本选择 | 冻结（沿用 E） |
| 空间来源 | Δ（target−pre；swap 用 Δ_dst） | 无 | 无 | 无（纹理基为结构先验） | 无（多材质原型） | 新增 FusionHead（pred+输入图+mask+band+coord+feat） |
| GAN | 关闭 | 关闭 | 开：gan_power=0.1，D dims32，lr≤3e-4 | 开：gan_power=0.05，D dims32，lr≤3e-4 | 开：gan_power=0.05，D dims32，lr≤3e-4 | 关闭 |
| Decoder | 冻结 | 冻结 | 冻结 | 冻结 | 冻结 | 冻结 |
| random_warp | 先开后关（Δ 对齐） | 关 | 关 | 关 | 关 | 开（src/dst 都扭曲） |
| lr | 7e-4 | 7e-4 | 7e-4 | 7e-4 | 7e-4 | 5e-4 |
| detail_hf_power | 1.3 | 1.3 | 1.3 | 1.3 | 1.3 | 1.3（DetailHead 冻结） |
| 迭代区间 | 212k→217,667 | 217,741→327,353 | 327,400→412,405 | 412,646→526,313 | 526,350→531,095（暂停） | 531,184→进行中 |
| 速度 | ~4.7 it/s | ~4.9 it/s | ~4.0 it/s | ~3.9 it/s | ~3.4–4.4 it/s | ~4.6 it/s |
| 关键结果 | 无明显效果（失败） | 无效果（失败） | 有效果但不明显（残差 RMS ~0.007、饱和 0%、梯度幅值几乎不变） | 目前最好（用户确认） | 有点细节，需要迭代（已暂停） | 进行中（待观察） |
| 代码提交 | 2fd71c24 / cbf7adc8 | c2d83a04 | 7b0f5bdb | c9e2ff98 | 6a217955 | cdfacd0a（F v3） |

> 实验 G（FlowFusion，进行中）：在 F 基础上加 FlowHead（低分辨率 2ch flow，±24px）与 flow 正则（fusion_flow_power=0.1），目标改为完整干净原图；配置同 F（freeze_fusion_only=True、random_warp=True、lr=5e-4、fusion_power=1.0、gan=0、detail 冻结），详见 6.G。

---

<a id="sec-8"></a>

## 8. 信息论统一解释

- 原图 x 可分解为低频结构 + 高频细节；decoder 是强有损压缩，H(高频|decoder 输出) 大。
- MSE/L1/DSSIM 最优预测是条件期望 E[细节|z]；条件不确定时 → 安全平均/模糊（实验 B）。
- GAN 改变优化目标为分布匹配/JS 散度，判别器编码数据集纹理流形先验（实验 C）；但生成器需高频自由度，否则 GAN 推不动（C 的幅值小、饱和 0%）。
- 实验 A：Δ 信息量足够，但 swap 用 Δ_dst 是错误身份侧信息（I(Δ_dst ; src 细节)≈0），且姿态错位 → 噪声；推理只有 dst 输入，无法从 dst 恢复 src 真细节，只能从模型学到的 src 身份/纹理先验采样（数据处理不等式）。
- 实验 D：坐标 sin/cos 基提供高频函数空间自由度，tex_proj 学系数，GAN 用真实纹理先验筛选/塑形，decoder 特征提供低频定位；三者信息源组合 → 目前最好。
- 率失真视角：像素重建损失保结构/身份/低失真，GAN 容忍部分像素失真换感知细节；护栏（tanh 残差、FiLM 限幅、GAN clamp、D lr 3e-4、小 gan_power）保持分布不跑偏。

---

<a id="sec-9"></a>

## 9. 论文与文献对照

完整检索见 DETAIL_LITERATURE_REVIEW.md。关键对应：

| 我们的现象/分支 | 论文 | 联系 |
|---|---|---|
| 分支 A 失败 | FaceShifter (1912.13457)、HifiFace (2106.09965)、SimSwap (2106.06340)、E4S (2310.15081) | 身份/纹理解耦；细节需来自正确身份表示而非 dst 残差 |
| 分支 B 平均解 | Perception-Distortion Tradeoff (1711.06077)、SRGAN (1609.04802)、ESRGAN (1809.00219)、pix2pix (1611.07004) | MSE 最优=条件均值；GAN/感知目标出纹理 |
| 分支 C GAN 有效但弱 | StyleGAN2 (1912.04958)、Texton/Noise Injection in StyleGAN-2 (2203.04221) | GAN 需高频原料/噪声/风格调制 |
| 分支 D 纹理种子有效 | StyleGAN2 noise inputs、Texton Broadcasting、Face SR with a high frequency highway | 显式高频通路/种子给生成器自由度 |
| VQ 材质码本方向 | VQFR (2205.06803)、CodeFormer (2206.11253)、RestoreFormer (CVPR 2022)、RestoreFormer++ (2308.07228)、DMDNet (2210.08160)、DFDNet (2008.00418)、VQ-VAE (1711.00937)、VQGAN (2012.09841) | 字典/码本提供纹理与身份先验，多材质避免平均 |
| 身份/感知约束（当前不做） | GFPGAN (2101.04061)、GPEN (2105.06070)、PSFRGAN (2009.08709)、ArcFace (1801.07698)、LPIPS (1801.03924) | 生成先验与身份约束；我们决定不加 ID/LPIPS，靠 GAN |
| 更新一代生成先验 | DiffBIR (2308.15070)、SUPIR (2401.13627) | 扩散先验，远期方向 |

---

<a id="sec-10"></a>

## 10. 当前最佳资产与复现说明

- 当前最佳：分支 D（已停止）
  - 备份：workspace/model_backups/Skip256Color_branchD_best_20261229-210251/
  - config 摘要：
    - detail_cond = none
    - freeze_non_detail = True
    - random_warp = False（src/dst 都不扭曲）
    - lr = 7e-4
    - detail_hf_power = 1.3
    - gan_power = 0.05；gan_patch_size = 16；gan_dims = 32
    - detail 头结构：48ch 空洞卷积 + FiLM + 16ch 坐标纹理种子（tex_proj 零初始化 0.1 缩放），单头 123,043 参数，双头可训练 246,086
- 解冻前解码器基线备份：workspace/model_backups/Skip256Color_decoder_frozen_baseline_20261229-002409/
- 相关文档：SKIP_COLOR_REPORT.md（颜色跳跃）、DETAIL_LITERATURE_REVIEW.md（论文检索）
- Git 关键提交：
  - 6c97a4de（B 方案 48ch 108k）
  - aac0e073（稳定性护栏）
  - 44db3fa9（输入图分支+恢复全模型）
  - 6eac6e9f（freeze_non_detail 时 dst 不扭曲）
  - 2fd71c24（分支 A Δ_hp）、cbf7adc8（分支 A 去高通）
  - c2d83a04（分支 B detail_cond=none + 笔记）
  - 7b0f5bdb（分支 C GAN dims32 + D lr init cap）
  - c9e2ff98（分支 D 纹理种子）
  - 8380b32b（SKIP_COLOR_REPORT.md）
  - e903ed49（DETAIL_LITERATURE_REVIEW.md）

---

<a id="sec-11"></a>

## 11. 下一步计划（待决策）

### 11.0 用户提出的新方向：融合模块（Fusion / 遮罩外融合）

- 目标：训练一个融合模块，把 **dst 输入图像** 与 **decoder 输出的人脸** 融合成完整人脸图像；模块主要负责遮罩外区域与 decoder 输出之间的融合，重点解决脸型边缘/遮罩边界的过渡（halo、接缝、色差）。
- 用户判断：训练融合模块可能需要开启随机扭曲（让输入与 decoder 输出存在差异，迫使模块学融合而不是直接复制）；这可能与细节增强模块（当前分支 E 是 random_warp=False）冲突，所以先暂停细节实验 E。
- 待讨论/设计的要点：
  - 架构：基础凸组合 base = m*pred + (1-m)*input，再加边界带（dilate mask - erode mask）修正网络/精修 alpha 与颜色匹配残差；预测精修 mask 或 edge gate；输入 dst 图、decoder 输出、预测遮罩、decoder 特征、CoordConv。
  - 训练：在 src/dst 重建上用完整图像 target 监督（遮罩外由输入提供），重点加权边界带；swap 无 target 时靠重建学到的融合器迁移。
  - 随机扭曲：F1 先不开（dst 不扭曲，边界对齐简单、可快速验证）；F2 再尝试 src 扭曲/边界带监督，避免输入与目标错位导致任务 ill-posed。
  - 与细节模块隔离：训练融合模块时冻结 DetailHead/decoder（或先用零初始化 DetailHead），避免相互干扰。

当前已确认：
- 不加 identity loss：decoder 已给正确身份，DetailHead 只做高频低幅残差，ArcFace/ID loss 没必要且可能压制自然纹理
- 不加 perceptual loss：GAN 已能承担真实感/纹理驱动（分支 D 验证）；LPIPS/感知损失本质是向 target 特征回归，可能拉回均值；保持 GAN 为唯一生成/真实感驱动
- 重点继续改善「高频/材质信息源 + GAN」：
  1. 随机纹理 latent / noise 注入：把固定 sin/cos 坐标基扩展为「坐标基 + per-sample 随机噪声 latent」，提高纹理多样性/输出熵（StyleGAN2/texton 路线）；注意推理视频帧间一致性
  2. VQ 材质码本：K×D 可学习材质原型，由 decoder 特征/区域选择/attention 混合（VQFR/RestoreFormer/DMDNet/VQGAN 路线），替代单一 FiLM 材质码与固定坐标模板
  3. 多尺度高频基 + 多尺度判别器：进一步提升纹理细节强度（代价：显存/速度）
  4. 数据质量核查：确认数据集目标本身的高频上限（若 target 本身模糊/压缩，模型只能靠先验补）

---

<a id="sec-12"></a>

## 12. 实验记录模板与规范

后续每开一个分支，按以下模板记录并追加：

    ### 实验 X：名称
    X.1 假设（要验证什么；预期现象）
    X.2 改动（结构/损失/输入/数据/公式；涉及文件与提交）
    X.3 配置表（detail_cond / freeze / warp / lr / detail_hf / GAN / batch / init）
    X.4 稳定性预热（启动 30–75s 日志与 loss；是否出现发散迹象）
    X.5 运行区间（iter 起止、时间、it/s、停止原因）
    X.6 观测指标（残差 RMS、遮罩内 L1、gradMag、饱和率、GAN gap/gain）
    X.7 用户观察与结论（有效/无效/最好；失败原因）
    X.8 备份与代码提交

规范：
- 每次改结构/输入先备份当前最佳模型（workspace/model_backups/...）
- 发散时先强杀训练进程（不保存），再回滚 dat/权重，记录原因
- 记录所有超参数变化与失败尝试（包括被回滚的）
- 重要结论同步更新第 8 章信息论解释与第 9 章论文对照
