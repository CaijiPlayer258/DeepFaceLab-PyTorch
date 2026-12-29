# SkipFusion Color 残差连接报告（-c 分支）

> 结论：这是目前已经确定可行且成功的改动 —— 编码器浅层颜色特征通过一条零初始化的残差连接注入 decoder 高分辨率特征，让输出 pred（尤其是 swap 的 pred）色彩明显更贴近输入/目标。原理简单、参数极少、对原有结构零破坏。

## 1. 问题背景

- SAEHD 的 encoder → inter（128 维隐空间）→ decoder 是一条很强的有损压缩链路，颜色/光照等低频信息在瓶颈里容易被丢掉或偏移。
- 解码重建时 pred 会出现偏色、发灰、肤色/环境光不跟输入走的问题；swap 时（src 身份 + dst 姿态/光照）decoder_src 输出的 pred_src_dst 色彩与 dst 目标差异更明显。
- 直接用全分辨率/全通道 skip 从 encoder 接 decoder 会把输入的高频细节、身份信息也带过去（泄漏捷径、参数和显存也大），不是我们想要的「只修颜色」。

## 2. 方案：低频颜色场的残差跳跃（SkipFusion color）

核心思想：把输入图浅层特征压缩成一个平滑的低频颜色场，再以残差加法注入 decoder。

设 encoder 最高分辨率浅层特征（skips['1']，即 E1）：

    p      = AvgPool_{1/16}(E1)                    # 空间降到 1/16，只留低频/平滑颜色布局
    f      = act( Conv1x1(e_ch -> 16)(p) )          # 压到 16 维颜色场（瓶颈）
    f_up   = BilinearUpsample(f, size = E1 分辨率)  # 回到高分辨率、保持空间平滑
    δ_skip = Conv1x1(16 -> d_ch*2)(f_up)           # 零初始化 -> 起点 δ=0（恒等）
    x_hi   = x_hi + δ_skip                         # 残差加法注入 decoder 高分辨率阶段

- 注入位置：decoder 的最高分辨率阶段（no-t 架构为 res2 之后；带 t 为 res3 之后，即 _SKIP_STAGE['hi']），在 decoder 尾部 out_conv / sigmoid 之前。
- 激活函数：沿用架构的 act（-c 分支为 cos 激活）。
- 零初始化：c2（16→d_ch*2）权重/偏置全 0 → 初始化时 δ=0，模型行为与没有 skip 完全一致（无损 warm-start），之后再慢慢学出颜色修正。
- 只保留 color 模式的一条 hi skip：没有 208/104/52 三级 full skip；低通道、1/16 pooling、1×1 conv，刻意只传颜色/光照低频场，不传细节和身份。

## 3. 各训练/推理分支怎么取 E1

| 输出 | decoder | 取的浅层特征 E1 | 注入的 SkipFusion |
|---|---|---|---|
| src 重建 pred_src_src | decoder_src | src 输入 warped_src 的 E1 | skip_src |
| dst 重建 pred_dst_dst | decoder_dst | dst 输入 warped_dst 的 E1 | skip_dst |
| **swap 输出 pred_src_dst** | decoder_src | **dst 输入 warped_dst 的 E1** | **skip_src** |
| swap no_code_grad | decoder_src | dst 输入 E1（detach） | skip_src |
| LIAE | decoder | src / dst 各自 E1 | skip_fuse |
| merge / 预览 / export | 同上 | 同上 | 同上 |

关键点：swap 的 pred_src_dst 走的是 skip_src + dst 的浅层颜色场（_fs_d = _skip_delta(skip_src, _sk_dst)），所以生成结果会直接继承 dst 输入的颜色/环境光，不再只靠 inter 隐空间去猜颜色；这正是 pred 色彩变好的主要来源。

## 4. 为什么有效（原理）

1. 颜色/光照是低频信号：肤色、环境光、曝光在空间上是平滑变化的；1/16 平均池化后的颜色布局已经足够表达，bilinear 上采样恢复回高分辨率后仍是平滑颜色场，不会引入高频纹理。
2. 绕开隐空间瓶颈：inter 只有 128 维、主要编码身份/结构；decoder 从它恢复颜色容易漂移。E1 保留了输入原始的 RGB 浅层信息，残差连接相当于给 decoder 一条「原始颜色参考」的快捷通道。
3. 残差加法不破坏结构：decoder 主分支仍照常学结构/身份；skip 只提供可学习的颜色修正 δ。零初始化保证训练初期完全不改变模型行为，学到的也是平滑修正量，不会把已有表征冲掉。
4. swap 色彩对齐：src decoder 自带的是 src 数据集的肤色/光照先验；用 dst 的 E1 生成 skip 残差后，pred_src_dst 的颜色会向 dst 输入靠拢，解决换脸色偏。
5. 防泄漏 & 省参数：1/16 pooling + 16 通道瓶颈 + 1×1 conv，使 skip 只能表达平滑颜色场，不能把 dst 的毛孔/五官细节搬过来；参数量极小（见下）。

## 5. 参数量 / 计算量 / 文件

- color SkipFusion 参数（当前 Skip256Color：e_ch=64, d_ch=128）：
  - c1: Conv1×1(64→16) = 64×16 + 16 = 1,040
  - c2: Conv1×1(16→256) = 16×256 + 256 = 4,352
  - 合计每分支 **5,392**；skip_src + skip_dst 共 **10,784** 参数（仅占模型 131M 的 0.008%）
- 计算量可忽略（只在 1/16 分辨率和 16 通道上做 1×1，之后上采样到浅层分辨率再做一次 1×1 投影）。
- 权重文件：<model>_skip_src.pth、<model>_skip_dst.pth（LIAE 为 skip_fuse.pth）。
- 与维度转换兼容：resize_dims.py 对 -c 分支支持 e_dims / d_dims 变化时的 SkipFusion c1 输入（e1 除法）与 c2 输出（d2 复制）映射。

## 6. 代码位置

- app/engine/core/leras/archis/DeepFakeArchi.py
  - _SKIP_STAGE 映射：hi = r2（无 t）/ r3（有 t）
  - SkipFusion（color 模式）：平均池化 1/16 → c1 → act → 上采样 → c2（零初始化）
  - Decoder.forward：x = x + skip_add['r2'/'r3']
- app/engine/models/Model_SAEHD/Model_pytorch.py
  - 架构后缀 -c：强制 skip_mode='color' + detail_enhance=True（旧 options 的 skip_mode/detail_enhance 不再读取）
  - skip_src / skip_dst 模块创建与 pth 列表；_encode_with_skips / _skip_delta
  - _forward_df：_fs_s = skip_src(E1(src))、_fs_d = skip_src(E1(dst))（swap）、_fd_d = skip_dst(E1(dst))；LIAE 用 skip_fuse
  - 启动日志：[SKIP] 架构分支 -c：skip_mode=color · detail_enhance=True
- 历史提交：ad80567e（skip color/full + detail 实验特性）、8b752379（架构后缀 -c = skip color + detail 分支）、764cd218（skip/detail 只由 -c 决定）、1098a8dd（resize_dims 支持 -c）

## 7. 验证与证据

- 已确认的定性结果：-c 分支启用后 pred 色彩明显改善（用户观察，视为已成功改动）；swap 输出的肤色/环境光更贴近 dst 输入，重建 pred 的偏灰/偏色减轻。
- 建议的定量 ablation（以后要出数字时）：
  - 将 skip_src.pth / skip_dst.pth 的 c2 权重临时置零（等价 no-skip），在相同样本上比较遮罩内与目标的颜色误差（mean |ΔBGR|、ΔE、色度通道 L1）与 DSSIM；
  - 或对比有无 skip 的 preview「原图 vs 合并预览」色差。
- 现有检查：日志确认 skip_src / skip_dst 参数量 5,392；预览/merge 走相同 skip 路径（已验证）。

## 8. 与 DetailHead 的边界

- SkipFusion color = 特征空间的低频颜色残差（负责色彩/光照）。
- DetailHead = 像素空间的高频细节残差（负责纹理/细节）。
- 两者正交、可同时启用（-c 分支同时包含两者）。颜色好 ≠ 细节好；这也是后来分支 D 专门用高频纹理种子 + GAN 攻细节的原因。

## 9. 使用注意

- 需要架构名带 -c（如 df-ud-c）；skip_mode 不是可选项，-c 自动强制 color + detail。
- 旧模型切 -c / 缺 skip pth 时：缺少存档会正常初始化（c2 零 → 起点无影响），不会破坏已有 decoder 权重；继续训练即可学出颜色。
- 想调节颜色强度可以调 c2 学习率/权重或把 pooling 从 1/16 改 1/8（会更跟局部颜色），但当前 1/16 + 16ch 已验证稳定有效，建议保持。
- 不要把它和高频细节头/原图输入分支混淆：skip 只保留平滑颜色场，靠 pooling 抑制了细节泄漏。
