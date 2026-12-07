# 51 · 让 fp16 真正稳定：选择性精度 + 激活值裁剪

> 目标：完全支持 fp16，不再需要回退 bf16。

## 先说清楚上一版结论错在哪

50 号文档里我写过「fp16 对这个模型物理不可行」。**那个结论是错的**，错在验证方式：
我直接把 down5 的输出 `y.half()`，没有让它经过 pixel_norm 归一化。实际链路是：

```
down5(fp32)   max=3.429e5
res5 (fp32)   max=3.974e6      <- fp16 上限 65504 的 60 倍
pixel_norm    max=6.288        <- 归一化回来了
转回 fp16     max=6.289  OK
```

**只要尾段在 fp32 下跑完、归一化之后再转回 fp16，下游就能继续用 fp16。**

## 依据的标准做法

来自 NVIDIA《Mixed Precision Training》和 PyTorch AMP 文档的三项技术：

1. **Loss scaling** —— 已有（`PrecisionKeeper`，本轮修了 backoff/growth 方向）
2. **选择性精度（selective precision）** —— 把数值上不稳定的少数层留在 fp32
3. **fp32 累加** —— `allow_fp16_reduced_precision_reduction = False`

下面是把 2 和 3 落到这个模型上的结果。

## 四处 fp32 安全区

### ① encoder 尾段（down5 + res5 + flatten + pixel_norm）

```
down4 输出   max=1.225e4                 fp16 尚可
down5 输出   max=3.429e5   (fp32)        超 fp16 5.2 倍
res5  输出   max=3.974e6   (fp32)        超 fp16 60 倍
pixel_norm   max=6.288     (fp32)        归一化回来
转回 fp16    max=6.289                  安全
```

**`res5` 才是真正的放大头**，只修 down5 不够。

### ② decoder 尾部（upscale3 + res3 + out_conv + sigmoid）

同一个 decoder，不同样本差 30 倍：

```
src 样本   res3 max=164       nan=0
dst 样本   res3 max=1.685e4   nan=34984
```

`ResidualBlock` 的 `act(inp + x)` 在输入偏大时会累积放大。这段通道只有
`d_ch*2 = 160`，换 fp32 代价很小。

### ③ decoder mask 分支（upscalem0..4 + out_convm）

`pred_dst_dstm` 有 3000 个 nan（占 416x416x2 的 0.87%），主分支干净。
mask 分支通道 `d_mask_ch*8 = 208`，比主分支的 640 小得多。

### ④ loss 计算

`fw` 全部转 float32 再算 loss（上一轮修）。

## 激活值裁剪：最后一道闸

即使有了上面四处，decoder 中段（upscale2 / res2）在个别样本上仍会冲到 6.5e4：

```
res2       fp16  max=6.509e+04  nan=31651
upscale2   fp16  max=6.512e+04  nan=142162
```

正常样本只有 ~2200，个别样本放大 30 倍 —— 正好顶到 65504。

所以加 `_fp16_clamp()`，只在 fp16 下把超范围值截到 **±60000**（留 8% 余量）：

```python
def _fp16_clamp(x, limit=60000.0):
    if torch.is_tensor(x) and x.dtype == torch.float16:
        return torch.clamp(x, -limit, limit)
    return x
```

用在三处：

- `act()` 里（LeakyReLU / cos 激活之后）
- `ResidualBlock` 的残差相加**之前** —— `inf + (-inf)` 会直接得 nan，先各自 clamp
- `Upscale` 的 `depth_to_space` 之后

**正常样本的值远小于 60000，clamp 是恒等变换，完全不影响数学。** 只有真的逼近溢出的
样本才被截断 —— 那些样本本来就要变成 inf 了。

## fp32 累加

```python
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
torch.backends.cudnn.allow_fp16_reduced_precision_reduction = False
```

默认 True 时 fp16 的 matmul 用半精度累加，K 维一长就丢精度 —— 不报错、不 nan，
只是结果慢慢跑偏。关掉后累加走 fp32，Tensor Core 硬件支持。

## 验证：真实 DF-UDT416 权重，fp16，59 步

```
#2  [0.7800][0.7385]
#3  [0.7374][1.1782]
#4  [1.0286][1.6789]
#5  [0.8535][0.5216]
...
#60 [0.6639][0.6640]

含 [nan] 的行    : 0
[NAN] iter 行数  : 0
是否降级          : 否 —— 全程 fp16
```

对比修复前：`encoder` 输出 `max=inf nan=216320`，第 2 步就 nan。

速度：317 步平均 **132 ms/iter**（含全部 fp32 安全区和 clamp）。

> bf16 侧的对照没测准（`target_iter` 被 dat 缓存覆盖，进程直接「已达标收工」），
> 所以这里不给出 fp16 vs bf16 的训练端对比数字。
> kernel 级参考：同样的 encoder 前向 fp16 3.73 ms / bf16 3.95 ms / fp32 9.15 ms。

## 现在 fp16 是安全的默认选项

之前 `Model_pytorch` 里那条「resolution>=384 或 ae_dims>=320 用 fp16 会溢出，
建议改 bf16」的警告可以降级成提示了 —— 它不再是必然结局。

降级机制（`_DEGRADE_AFTER = 3`）仍然保留，作为安全网：万一将来改了 archi 或
权重分布超出预期，3 步内自动降到 bf16 继续，不会空转。
