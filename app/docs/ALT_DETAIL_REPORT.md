# 256 微观细节备选方案：证明 + 实验技术报告

> 数据：src = workspace/haixiu7（8816×512），dst = workspace/data_dst/aligned（34858×512）
> 真实 pred_pre：从备份 Skip256Color_branchD_best（iter 526318）手动加载
> encoder/inter/decoder_src/decoder_dst/skip_src/skip_dst，在 512 对齐人脸上前向得到
> 验证集：src 50 脸（150 ROI crop）+ dst 100 脸（300 ROI crop），train 4500 ROI crop
> 环境：RTX 5070 Laptop 8GB；pilot 模型 fp32
> 代码：app/tools/detail_roi_pilot/；输出：workspace/experiments/real_roi_detail/

## 0. 前情

上一轮否定了：ROI2x + 512 L1、StyleNoise/FiLM、训练期 512 aux 头、64×64 弱 PatchGAN、宽 64 容量。
本轮按“先尝试证明，再实验，再判定成功/失败”的流程，寻找其它方案。

## 1. 理论证明：L1 下均值与众数同风险

已在 Lean 4.15 + Mathlib 中形式化并通过编译（app/docs/lean/MicroDetail.lean）：

- twoPointL1Risk_eq：目标为 c-a 和 c+a（等概率）时，任意 e ∈ [c-a, c+a] 的
  expected L1 risk = (|e-(c+a)| + |e-(c-a)|)/2 = a。
- mean_and_mode_same_L1_risk：条件均值 e=c 与正众数 e=c+a 的 L1 风险完全相同（=a）。
- mean_vs_mode_MSE：平方误差下，均值 MSE=a²，众数 MSE=2a²；均值严格更优。

结论：**L1 的最优解不唯一**；均值是 MSE 最优但模糊，众数/离散样本可以在不增加 L1
风险的前提下输出非零细节。因此：

- “离散残差众数分类”或“高分辨率示例检索记忆”在理论上是合理的备选方向；
- 但能否学会众数/检索准确，是经验问题，必须实验验证。

另两个基本事实：

- 512→256 的插值核（area vs Lanczos）只改变目标的高频能量；若高频在给定 256 输入下不可预测，
  L1 条件均值不变，模型输出 sharpness 不会自动提高；
- 残差幅度上限若不造成 truncation，也不是 L1 模糊的主因。

## 2. 方案 B1：离散残差众数分类头

思路：对每个像素/通道把 residual r = target64 - input 分到 K=16 个 bin（范围 [-0.5,0.5]），
CNN 预测每个 bin 的 softmax，训练用 cross-entropy；推理取 argmax 中心值（mode）。
对应上面的众数理论。

结果（真实 pred_pre，5000 step，batch 16）：

| 输出方式 | L1 ↓ | PSNR ↑ | sharpness | 目标 sharp |
|---|---|---|---|---|
| argmax | 0.35561 | 8.66 | 0.08494 | 0.06788 |
| expectation | 0.11695 | 17.14 | 0.06241 | 0.06788 |

判定：**失败**。逐像素独立 argmax 产生大量黄/蓝块与噪声伪影，L1/PSNR 严重恶化；
CE loss 在 5000 step 也未收敛好（1.6→1.8）。原因是逐像素多峰选择缺少空间一致性，
且真实 residual 条件分布未必是低熵多峰。若继续，需要 RGB 联合码本 + 空间平滑/路由网络。

## 3. 方案 B2：锐化 256 目标（INTER_LANCZOS4）

思路：生成 target64 时用 512 ROI crop 的 Lanczos4 下采样替代 area 下采样，让监督目标本身更锐。

- target sharp：area 0.06788 → Lanczos 0.07847
- Base3（32ch）训练 5000 step 后，对标准 area 目标评估：
  - L1 0.058485，PSNR 22.574，sharpness **0.051091**（对比标准目标训练 Base3：0.058380 / 22.586 / 0.051092）

判定：**失败**。输出 sharpness 几乎逐位相同；模型仍回归到输入条件下的均值，
目标锐化没有改变可预测的细节。

## 4. 方案 B3：去掉残差幅度上限

思路：检查 Base3/DetailHead 的 0.15×tanh 残差限制是否压住了细节。

| 残差参数化 | L1 ↓ | PSNR ↑ | sharpness |
|---|---|---|---|
| 0.15×tanh（基线） | 0.058380 | 22.586 | 0.05109 |
| 0.3×tanh | 0.058409 | 22.580 | 0.05106 |
| 无上限 | 0.058414 | 22.580 | 0.05107 |

判定：**失败**。残差上限不是瓶颈；L1 最优解仍为条件均值。

## 5. 方案 B4：身份示例高分辨率记忆（最近邻检索）

思路：DFL 模型通常固定一个 src 身份。把 src 训练集的 512 高分辨率 face 裁成 3 个 ROI，
保存每个 ROI 的 256-grid target64 作为“身份记忆 bank”；推理时用 pred_pre ROI 的
16×16 RGB 特征找同 ROI 最近邻，取回该样本的 sharp target64，按 alpha 与原输入混合。
理论依据：L1 均值 vs 众数同风险；bank 是来自训练数据的身份先验（不是 256 输入的信息）。

### 5.1 src 自重建验证集（50 张 held-out src 脸，150 crop，bank=1500 crop）

| 方法 | L1 ↓ | PSNR ↑ | sharpness | 目标 sharp |
|---|---|---|---|---|
| pred_pre 输入 | 0.04979 | 22.26 | 0.06052 | 0.06829 |
| Base3 回归基线 | 0.04729 | 24.21 | 0.05982 | 0.06829 |
| 检索 alpha=0.5 | 0.04517 | 25.02 | 0.05876 | 0.06829 |
| 检索 alpha=0.75 | 0.04819 | 24.83 | 0.06238 | 0.06829 |
| 检索 alpha=1.0 | 0.05474 | 24.10 | 0.06832 | 0.06829 |

速度（GPU，3 ROI/bank 1500）：约 **0.58 ms/脸**；bank 存储 target64 1500×64×64×3 ≈ 18 MB（可 int8 压缩）。

判定：**部分成功**。alpha=1 的 sharpness 达到目标（0.06832 vs 0.06829），alpha=0.75
sharpness 高于 Base3（0.06238 vs 0.05982）且 PSNR 高于 Base3（24.83 vs 24.21），
但 L1 略差；alpha=0.5 L1/PSNR 最优但 sharpness 没升。说明检索确实能带入细节，
但存在匹配误差/混合 tradeoff。

### 5.2 真实换脸 branch（decoder_src(dst_code)，60 张 dst 脸，180 crop）

| 指标 | 值 |
|---|---|
| 换脸 pred_pre sharpness | 0.04884 |
| bank target sharpness | 0.07201 |
| 检索 NN MSE（self-recon 验证集） | 0.00361 |
| 检索 NN MSE（swap 查询） | 0.01227（3.4× 更远） |
| alpha=0.5 / 0.75 / 1.0 sharpness | 0.04721 / 0.05018 / 0.05528 |

判定：**失败（当前检索特征）**。swap 输出使用 dst 的姿态/表情/光照，查询分布漂移导致
最近邻 MSE 变为 3.4 倍；alpha=1 视觉上出现发型/眼神/眼角不匹配、ghost 伪影；
alpha=0.75 仅有很小 sharpness 提升。随后测试了 8×8/16×16、bank 输入特征 vs bank 目标
低通特征、拼接特征、逐特征归一化等匹配键（swap_retrieval_v2.py）：归一化后 NN MSE
反而升到 0.37–0.41，其他键在 0.0123–0.0136 附近，对齐误差无决定性改善；
必须改成姿态/表情鲁棒的身份关键特征，或对 bank 做对齐/重投影，才能用于换脸。

## 6. 方案 B5：训练期局部对比度（local std）约束

思路：L1 + λ * L1(local_std(pred), local_std(target))，5×5 local std；推理零额外开销。
理论：加入二阶局部统计约束可选出非均值高对比解。

| λ | L1 ↓ | PSNR ↑ | sharpness ↑ |
|---|---|---|---|
| 0 | 0.05838 | 22.586 | 0.05109 |
| 0.25 | 0.05854 | 22.557 | 0.05179 |
| 0.5 | 0.05867 | 22.532 | 0.05255 |

判定：**失败（收益太小）**。λ=0.5 仅把 sharpness 从 0.0511 提到 0.0526（+2.9%），
离目标 0.0679 仍很远，且 L1/PSNR 变差；继续加 λ 很可能产生伪影/噪声。

## 7. 本轮结论

| 方案 | 证明/动机 | 实验结论 |
|---|---|---|
| B1 离散残差众数（逐像素 bin CE + argmax） | Lean 已证 L1 均值/众数同风险 | **失败**：逐像素伪影严重 |
| B2 Lanczos 锐化 target | 目标高频更高 | **失败**：输出 sharpness 不变 |
| B3 去残差上限 | 解除幅度限制 | **失败**：无变化 |
| B4 身份高分辨率示例检索（src 自重建） | 示例记忆提供非均值细节 | **部分成功**：sharpness 达目标、0.58ms；L1/PSNR 有权衡 |
| B4 身份示例检索（swap） | 同上 | **失败**：特征域漂移，姿态/表情不匹配 |
| B5 local std 对比度损失 | 二阶统计约束 | **失败（收益太小）** |

**最有希望的方向**：B4 身份高分辨率记忆（前提是把检索键改成姿态/表情鲁棒特征，
或用可学习路由/注意力从 src bank 取细节），配合边界融合和 L1 权重微调；
其次是真正有效的全脸/大 patch GAN（branch D 已有坐标纹理种子的正向证据）。
逐像素离散众数在缺少空间一致性和联合 RGB 码本时不可行。

## 8. 复现与产物

- Lean 定理：app/docs/lean/MicroDetail.lean（twoPointL1Risk_eq / mean_and_mode_same_L1_risk / mean_vs_mode_MSE）
- 实验脚本：
  - mode_pilot.py（B1）
  - target_filter_pilot.py（B2）
  - residual_cap_pilot.py（B3）
  - retrieval_pilot.py / swap_retrieval_pilot.py（B4）
  - loss_std_pilot.py（B5）
- 结果文件（workspace/experiments/real_roi_detail/）：
  - mode_K16_results.json / mode_compare.png
  - target_filter_results.json
  - residual_cap_results.json / residual_cap_compare.png
  - retrieval_results.json / retrieval_compare.png
  - swap_retrieval_results.json / swap_retrieval_compare.png
  - stdloss_results.json / stdloss_compare.png
