# 43 · 训练精度（fp32 / bf16 / fp16 / fp8）

一句话：**训练精度是一个四档选项，不是布尔开关**。fp16 需要梯度缩放才不会下溢，
fp8 在本架构上没有收益。三层 NaN 保护兜底，连续出问题自动降级。

## 1. 为什么不是一个布尔

4.1 以前只有 `use_bf16`（bool）。这导致：

* **fp16 走不通** —— 没有 GradScaler，梯度小于 6e-5 直接冲成 0，训一会儿就死；
* **fp8 完全没路** —— 连选项都没有；
* **NaN 只能事后发现** —— `nan_guard` 默认关，炸了就静静变成一条直线，
  用户只看到 loss 不动了。

现在 `options["precision"]` 是一个字符串，取值 `fp32` / `bf16` / `fp16` / `fp8`。
老模型（dat 里没有这个键）在加载时从 `use_bf16` 迁移：`True -> bf16`、`False -> fp32`，
行为完全不变。

## 2. 四档的实际差别

数值范围（torch.finfo）：

| 精度 | max | min_normal | 有效位数 | 溢出风险 |
|------|-----|-----------|---------|---------|
| fp32 | 3.40e38 | 1.18e-38 | ~7 | 无 |
| bf16 | 3.39e38 | 1.18e-38 | ~2.4 | **几乎没有**（范围等同 fp32） |
| fp16 | 6.55e4 | 6.10e-5 | ~3.3 | **下溢**（小梯度被冲成 0） |
| fp8 e4m3 | 4.48e2 | 1.56e-2 | ~2 | 上下都窄，必须逐张量缩放 |

实测（SAEHD df-ud 256、batch 4、同一套数据）：

| 精度 | 每次迭代 | 相对 fp32 |
|------|---------|----------|
| fp32 | 99 ms | 1.00x |
| bf16 | 63 ms | 1.57x |
| fp16 | 58 ms | 1.71x |
| fp8（落到 bf16） | 61 ms | 1.62x |

**默认 bf16**：范围和 fp32 一样，几乎不会溢出，速度已经是 fp32 的 1.57 倍。
fp16 再快 10%，代价是要靠缩放兜下溢 —— 只有在明确追速度且已经在跑 bf16 时
才值得换成 fp16。

## 3. fp16 的缩放（手写的，不是 GradScaler）

`torch.cuda.amp.GradScaler` **用不了**：它内部遍历 `opt.param_groups`、调用
`opt.step()` / `opt.zero_grad(set_to_none=...)`，而本项目的 Adam / AdaBelief /
Lion 是自定义实现，只有 `self.params` 列表，`zero_grad()` 不接受参数。
第一版直接挂 GradScaler，fp16 一启动就 `AttributeError: Adam object has no
attribute param_groups`。

改成等效实现（`core/precision.py` 的 `PrecisionKeeper`）：

```
scale = 2**16
(loss * scale).backward()      # scale_backward
grad /= scale                  # step 里 unscale
梯度有 inf/nan -> 跳过 step, scale *= 2（上限 2**24）
梯度正常       -> step,      scale /= 2（下界 1，到 1 就停用缩放）
```

这就是 AMP 的完整算法。实测：

* 缩放正确：dL/dp = 3 时 grad = 3 x 65536 = 196608，unscale 后归零，scale 收敛到 32768
* 溢出保护：grad = inf 时 step 返回 False，参数 5.0 不变，scale 翻倍到 131072

## 4. 三层 NaN 保护

按代价从低到高，任一层命中就丢弃这一步：

| 层 | 检查什么 | 代价 | 什么时候开 |
|----|---------|------|-----------|
| 1. loss | `torch.isfinite(loss).all()` | 可忽略 | **总是开** |
| 2. 梯度 | 扫一遍参数 `.grad` | 约 4%（6.40 -> 6.11 it/s） | fp16/fp8 强制，bf16/fp32 看 `nan_guard` |
| 3. 权重 | 每 100 步抽检 `.parameters()` | 每 100 步一次 | 训练期总是开 |

第 3 层不能省：**Adam 的 v 累加器爆掉时，梯度本身是有限的**，只有 step 之后
权重才变 inf —— 层 1 和层 2 都查不出来。

## 5. 自动降级

连续 20 步被判为非有限，说明当前精度在这套模型/数据上站不住，沿
`fp8 -> fp16 -> bf16 -> fp32` 退一级，日志说明原因，训练继续。
已经是 fp32 还不行才提示降 lr / 开 `lr_warmup_steps`。

降级时同步更新 `use_bf16` / `use_fp16` / `use_fp8` 三个派生属性，
免得归档逻辑读到旧值。

## 6. FP8 为什么没有真正接进来

**结论：在本架构上做了也没用。** 依据：

```
conv2d   fp32   1.21 ms
         bf16   0.53 ms
         fp16   0.55 ms
         fp8    不支持 —— cuDNN 没有 Float8 卷积核
                RuntimeError: getCudnnDataTypeFromScalarType() not supported
                        for Float8_e4m3fn

Linear   fp32   7.73 ms
         bf16   3.90 ms
         fp8    2.20 ms      <- 1.8x，只有这里快
```

而 SAEHD df-ud 256 的 FLOPs 构成（按层宽/分辨率估算）：

```
encoder conv  ≈ 0.12 G
decoder conv  ≈ 0.23 G
inter linear  ≈ 0.02 G
conv 占比     ≈ 95.3%
```

FP8 的理论收益上限 = 4.7% x (1 - 1/1.8) ≈ **2%**，而 per-tensor 缩放要额外算
scale、多做一次 cast、反向还要把 scale 传回去 —— 大概率把这 2% 吃回去。

所以 `precision="fp8"` 现在**落到 bf16 跑**（`_AUTOCAST` 里 fp8 映射到
bfloat16），界面上保留这一档，等 cuDNN 支持 fp8 卷积再打开。
那 94.2 TFLOPS 的 matmul 只在 4.7% 的算子上兑现，整体看不出来。

## 7. 怎么用

**界面**：训练器 → 训练参数 → 「训练精度」四选一，旁边有「NaN 保护」开关。

**代码**：

```python
from core import precision

keeper = precision.PrecisionKeeper(opts.get("precision"), enabled=is_training)
with torch.cuda.amp.autocast(dtype=keeper.autocast_dtype,
                            enabled=keeper.autocast_dtype is not None):
    loss = forward(...)
    keeper.scale_backward(loss)
keeper.step(opt, params=params)
keeper.update()
```

`keeper.stats()` 返回 `{precision, skipped, nan_streak, degraded_to, uses_scaler,
scale, last_skip_reason}`，可以直接推到 WebUI。
