# Lean 形式化骨架：256 微观细节的数学下界

本目录是对应 app/docs/STYLEGAN_AND_DETAIL_DESIGN.md 的有限维 Lean 4 形式化骨架。

## 文件

- MicroDetail.lean：Lean 4 + Mathlib 形式化文件（已编译通过，无 sorry）
- lakefile.lean / lean-toolchain：Lean 4.15.0 + Mathlib v4.15.0 项目配置
- README.md：本说明

## 已证明的定理（数学骨架）

1. **下采样混叠 / 多解（信息不可辨识）**
   - downPair_not_injective：
     存在两个不同的高分辨率两像素块，它们的低分辨率和相同。
   - downPair_add_zero_sum：
     给高分辨率块加上零和扰动 (t, -t)，低分辨率观测不变。
   - zero_sum_perturbation_distinct：
     只要 t ≠ 0，高分辨率输入确实改变了。
   - 含义：仅凭 256 下采样观测，无法唯一确定高分辨率眉毛/睫毛；
     高频扰动可落在下采样算子的核里。

2. **两假设贝叶斯风险下界（概率/估计）**
   - two_hypotheses_bayes_lower_bound：
     两个等概率高分辨率假设 h0, h1 映射到同一观测时，对任何估计器 g，
     (h0 - h1)^2 ≤ 2 * totalSqErr h0 h1 g。
   - two_hypotheses_bayes_lower_bound_avg：
     等价地，平均平方误差 ≥ (h0 - h1)^2 / 4。
   - 含义：当高频在观测条件中不可区分时，任何算法（包括神经网络）都不能把
     条件方差降到 0；这是信息论/贝叶斯风险层面的硬下界，而不是训练技巧问题。

3. **2x 上采样 / 成对求和下采样（PixelShuffle 的有限线性玩具模型）**
   - down4_up2：
     2x 复制上采样后再做 pair-sum 下采样 = 输入 × 2；
     除以 2 后即左逆（upsample 不丢低分辨率信息）。
   - down4_not_injective：
     两个不同的高对比棋盘格高分辨率图案，经过 pair-sum 下采样后完全一样。
   - 含义：内部 2x 网格可以编码/合成 256 网格上看不出的亚像素对比，
     但最终下采样必然丢弃部分高频；所以高分辨率合成必须配合先验/监督/判别器，
     不能仅靠“放大再缩小”这一线性操作凭空保证细节变好。

4. **L1 风险：均值与离散众数（新方案理论依据）**
   - twoPointL1Risk_eq：两个等概率目标 c-a, c+a 下，任意 e ∈ [c-a, c+a] 的 L1 风险都是 a；
   - mean_and_mode_same_L1_risk：条件均值 c 与正众数 c+a 的 L1 风险相同；
   - mean_vs_mode_MSE：平方误差下均值 MSE=a^2，众数 MSE=2a^2，均值严格更优。
   - 含义：L1 回归会选模糊均值，但离散/检索/模式预测可以零额外 L1 风险地输出非均值锐利细节；
     这为“离散残差众数/示例检索记忆”方案提供理论依据。

## 这里没有证明（也不能作为普遍 Lean 定理证明）的内容

- DetailROI + StyleNoise + 分层 FiLM + 部件判别器在真实人脸数据上能提升睫毛/高光/唇纹的主观画质；
- SGD/Adam 在这个非凸深度网络上会收敛到更好的解；
- 某一具体训练配置的 FID/KID/ArcFace 指标、是否过拟合；
- 推理在目标 GPU 上实际增加多少毫秒（只能实测；可形式化的只是 FLOPs/参数量上界）。

这些属于经验命题，验证方式是 STYLEGAN_AND_DETAIL_DESIGN.md 第 9 节的 A/B 实验矩阵。
Lean 能证明的是必要性/边界/有限线性机制，而不是具体深度网络的泛化效果。

## 如何检查

已在本机实际编译验证：

- 工具链：Lean 4.15.0（lean-4.15.0-windows）
- 依赖：Mathlib4 v4.15.0（通过 lake exe cache get 预编译缓存）
- 结果：lake env lean MicroDetail.lean 退出码 0；无 sorry；上述定理全部通过

本机验证步骤（从本目录起）：

    lake update
    lake exe cache get
    lake env lean MicroDetail.lean

说明：MicroDetail.lean 使用窄导入（Mathlib.Data.Real.Basic / Mathlib.Tactic.Ring /
Mathlib.Tactic.Linarith / Mathlib.Tactic.FinCases），不依赖 Mathlib 全量 import。
