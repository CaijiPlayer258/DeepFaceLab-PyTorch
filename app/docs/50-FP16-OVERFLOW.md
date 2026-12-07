# 50 · fp16 溢出：完整排查与结论

## 症状

DF-UDT416 开 `precision=fp16` 后**几乎每迭代都出 nan**，连续 16,000 步空转。
bf16 / fp32 都正常。

## 排查路径（按发现顺序）

### ① 动态缩放方向写反了（已修，`bd749d5`）

`PrecisionKeeper.step` 里：

```python
# 溢出时
self._scale = min(self._scale * 2.0, 16777216.0)   # 放大 —— 错
# 成功时
self._scale = max(self._scale / 2.0, 1.0)          # 缩小 —— 错
if self._scale <= 1.0:
    self._scaler = None                            # 干脆关掉 —— 更错
```

标准 GradScaler 是**溢出减半、连续成功才翻倍**。写反的后果是正反馈：
越溢出越放大 → 更容易溢出 → 永远溢出；偶尔成功又把 scale 压到 1 并关掉 scaler，
fp16 彻底失去保护。

改成 `_GROWTH_INTERVAL = 2000` 的 growth/backoff 语义后，单元验证：

```
连续溢出 5 次     65536 -> 32768 -> 16384 -> 8192 -> 4096 -> 2048
连续成功 2000 次  2048 -> 4096
极端溢出 30 次    scale=1.0，scaler 仍在
```

### ② 梯度检查从来没跑过（已修，上一轮 `a242a28` + `4e6c09b`）

- `iter_tensors` 不认本项目模型的层挂载方式（`self.encoder` / `self.inter` …），返回空列表
- `_opt_params` 只认 `param_groups`，自定义 Adam 只有 `self.params`，返回空列表

空列表的后果：`_unscale_` 不执行（梯度保持 65536 倍）、`grads_all_finite([])` 返回 True。

### ③ loss 在 fp16 下算（已修，`8a5fe5c`）

`fw` 只在 `use_bf16` 时转 float32，fp16 时保持 half 直接进 `_recon_losses`。
改成无条件转 fp32。

### ④ pixel_norm 的 `x**2` 溢出（已修，`6c76f1b`）

```python
x = x / torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + epsilon)
```

fp16 下 `x**2` 在 |x| >= 256 时变 inf，`x / sqrt(inf) = 0` —— **静默抹平整条特征**。
改成 fp32 下算。

## 真正的根因：encoder 激活值逐层放大 10 倍

用 `DFL_DEBUG_NAN=2` 在 `Downscale.forward` 里逐层打点（默认关闭）：

```
down1  输入 max=1        -> conv 后 11.69    -> act 后 2.723
down2  输入 max=33.59    -> conv 后 252.8    -> act 后 173.4
down3  输入 max=173.4    -> conv 后 1527     -> act 后 1100
down4  输入 max=1100     -> conv 后 13540    -> act 后 12250
down5  输入 max=12250    -> conv 后 65500    -> nan=5621   <- 撞 fp16 上限 65504
```

**每层放大约 10 倍，到 down5 正好 65500，比 65504 只差 4。**

## 排除掉的怀疑对象

| 怀疑 | 实测 | 结论 |
|---|---|---|
| conv 本身溢出 | max\|w\|=4.949 时输出才 254 | 不成立 |
| dense1/dense2 溢出 | encoder 输出 500 时 dense2 才 165 | 不成立 |
| 权重坏了 | encoder/inter/decoder 全部 `非有限 0`，max\|w\| 与 11-29 备份一致 | 不成立 |
| loss 计算溢出 | 转 fp32 后仍 nan | 不是主因 |
| pixel_norm 溢出 | 修了仍 nan（它在 down5 之后） | 独立的正确性问题 |

## 结论

**fp16 对这个模型（DF-UDT416，ae320/e80/d80，激活峰值 6.5e4）物理不可行。**
它的 65504 上限刚好卡在 down5 的输出上，少一点都不行。

这不是代码 bug，是数值范围的硬约束。bf16 有和 fp32 相同的 8 位指数范围
（上限 3.4e38），同样的模型完全没问题。

## 降级阈值 20 -> 3（`8a5fe5c`）

既然 fp16 迟早要降级，就别浪费 20 步。实测：

```
#2 #3 #4   nan                      <- fp16 溢出
#5         [0.5834][0.8509]         <- 已降到 bf16
#6 ~ #12   全部正常
```

## 建议

1. **大模型（r384+，ae320+）直接用 bf16**，不要用 fp16
2. 小模型（r256 以下）fp16 通常没事，激活值量级小得多
3. 如果非要 fp16，唯一可靠的信号是：看前几步 loss 是否 nan。现在 3 步内会自动降级，
   不会再有「连续 16000 步空转」

## 调试工具

`DFL_DEBUG_NAN` 环境变量（默认关闭，零开销）：

```
DFL_DEBUG_NAN=1   在 fw 之后逐项报告非有限的输出（src_code / pred_src_src …）
DFL_DEBUG_NAN=2   额外在 Encoder.flatten 处打点（定位激活值量级）
```
