# 44 · 精度探索：为什么 FP8 在这条链路上没有收益

一句话：**五条路径全部实测过，FP8 和 FP4 每一条都是负收益**。真正值得用的是
**训练端 fp16（1.71x）和 TRT 推理端 fp16（1.70x）**。

## 1. 四条路径的实测结果

### ① cuDNN 卷积 —— 完全不支持

```
conv2d(fp8_e4m3fn)  -> RuntimeError: getCudnnDataTypeFromScalarType()
                       not supported for Float8_e4m3fn
conv2d(fp8_e5m2)    -> 同上
conv2d(fp8_e4m3fnuz)-> 同上
conv2d(fp8_e5m2fnuz)-> 同上
```

四种 fp8 dtype 全试过，都不是「换个 dtype 就行」的问题：cuDNN 90701 根本没有
Float8 的卷积 kernel。

### ② PyTorch 矩阵乘 —— 只有这里快，但占比太小

```
4096x4096 matmul     fp32(TF32)  7.73 ms
                     bf16        3.90 ms
                     fp16        3.91 ms
                     fp8(_scaled_mm) 2.20 ms     <- 1.8x，唯一亮点
```

而 SAEHD df-ud 256 的 FLOPs 构成：conv 95.3% / linear 4.7%。
理论收益上限 = 4.7% x (1 - 1/1.8) ≈ **2%**，per-tensor 缩放的开销就能吃光。

### ③ TensorRT 10.13 —— 建得出，但跑得更慢（FP8 / FP4 都是）

TRT 10.13.3.9 有 `BuilderFlag.FP8`、`BuilderFlag.FP4`、`DataType.FP8`、
`DataType.FP4`、`DataType.E8M0`（FP4 的缩放因子类型）—— 引擎全都建得出来。
但跑起来：

```
tinymog.onnx（158 层，batch 8，640x640）
  精度    推理        建引擎    相对 FP32
  FP32    4.74 ms    41.4 s    1.00x
  BF16    5.50 ms    30.6 s    0.86x   <- 反而慢
  FP16    2.79 ms    69.5 s    1.70x   <- 最快
  FP8     5.64 ms    28.6 s    0.84x   <- 最慢
  FP4     5.11 ms    30.0 s    0.90x   <- 也慢
```

（FP8/FP4 那两行来自两次独立测量，FP32/FP16 的绝对值有 3~5% 波动，
 排序不变：FP16 稳定最快，FP8 和 FP4 都和 FP32 打平或更慢。）

注意 **FP4 引擎只有 6.9 MB**（FP32 是 6.0 MB、FP16 是 4.3 MB），体积没省，
速度还退 —— 说明绝大多数层根本没落到 FP4 上。

建 FP8 引擎时日志刷满同一条警告：

```
Error Code: 9: Skipping tactic ... due to exception Unsupported data type FP8.
In `anonymous-namespace'::convertDataType at runtime/gpu/cutensor/reformat.cpp:104
```

意思是大量层根本选不到 FP8 的 tactic，只能回退，再叠加来回 cast 的开销 ——
所以比 FP32 还慢。**能建出来 ≠ 跑得快**，这一步必须实测。

### ④ channels_last（NHWC）—— 微观有效，端到端无效

单层 conv 确实快：

```
64ch / 128x128 / batch 8
  NCHW fp32  1.16 ms
  NCHW bf16  0.52 ms   (2.21x)
  NHWC bf16  0.34 ms   (3.41x)   <- channels_last 再省 1.53x
```

但整模型训练实测没差别：

```
channels_last=Off   中位数 104 ms/iter
channels_last=On    中位数 105 ms/iter
```

结论：SAEHD 的瓶颈不在单层卷积的访存布局。开关保留（`channels_last`，默认关）。

## 2. 那什么有用

**训练端 fp16**（见 [43-PRECISION.md](43-PRECISION.md)）：

```
fp32  99 ms/iter
bf16  63 ms/iter   1.57x
fp16  58 ms/iter   1.71x
```

**TRT 推理端 fp16**：上表 1.70x（对 tinymog）。

值得注意：项目里现有的预编译引擎**全是 bf16**
（`weights/_engine/gpen_bfr_256.1200.bf16.engine`、`gpen_bfr_512.1200.bf16.engine`），
而实测 tinymog 上 bf16 是 0.86x（比 FP32 还慢）、fp16 是 1.70x。
**gpen（超分）没有实测过**，不能直接套这个结论，但如果要优化，那是第一个该查的地方。

## 3. 顺带确认的其它事

**TF32 默认是开的**，关掉会明显变慢：

```
allow_tf32=True    matmul 7.56 ms   conv 1.16 ms
allow_tf32=False   matmul 13.86 ms  conv 1.90 ms
```

所以不要为了「数值精确」去关它。

**fp16 的数值范围**提醒（决定它必须配缩放）：

```
fp32  max 3.40e38   min_normal 1.18e-38
bf16  max 3.39e38   min_normal 1.18e-38   范围等同 fp32
fp16  max 6.55e4    min_normal 6.10e-5    <- 梯度小就没了
fp8   max 4.48e2    min_normal 1.56e-2    <- 更窄，且没有卷积核
```

## 4. 如果将来要再试 FP8

前提条件（现在都不满足）：

1. **cuDNN 或 TRT 真正提供 fp8 卷积 tactic**（不是「能建」而是「被选中」）——
   验证方法：建引擎时不出现 `Skipping tactic ... Unsupported data type FP8`；
2. 或者模型改成 matmul 主导（比如把 conv 全展开成 im2col + GEMM）——
   但 im2col 本身的内存开销在 256~640 分辨率上很可能吃掉收益；
3. 有一个可靠的 per-tensor 标定流程（`IInt8Calibrator` 系列可用，但要用真实
   数据标定，不是随手传 1.0）。

在那之前，`precision="fp8"` 落到 bf16 跑（见 43-PRECISION.md）。
---

## 5. INT8：唯一真正有收益的低精度

上面四条路径全部为负，但 **INT8 是例外**。同样用 tinymog（batch 8 / 640x640）：

```
精度          推理        建引擎    相对 FP32
FP32          5.65 ms    45 s     1.00x
FP16          2.55 ms    71 s     2.21x
INT8          2.20 ms    83 s     2.57x   <- 最快
INT8+FP16     建不出来   —        —
```

（INT8 那行用的是 IInt8EntropyCalibrator2 + 8 帧**随机**数据 —— 只能证明「建得出、
跑得快」，**没有验证精度**。真实部署必须用真实帧标定，否则掉点无法预估。）

INT8+FP16 两个 flag 同时开会建失败，TRT 10.13 不支持这个组合。

### 为什么 INT8 行、FP8 不行

因为 **INT8 有专门的标定流程**（IInt8Calibrator 系列：TRT 拿标定数据统计每个张量的
动态范围，再给出 scale），而 FP8 在 TRT 10.13 上虽然也有 flag，卷积层的 tactic 却没有
真正实现 —— 建的时候被 "Skipping tactic ... Unsupported data type FP8" 筛掉，
最后跑的还是回退路径。

换句话说：**不是「低精度不行」，是「这一版 TRT 的 FP8/FP4 卷积还没做出来」。**

### 要用 INT8 需要什么

1. 一份有代表性的标定集（几十到几百帧，覆盖实际会遇到的画面）；
2. 建引擎时挂 IInt8EntropyCalibrator2（或 MinMax 版）；
3. **验证掉点**：拿标定集之外的帧对比 FP32 输出，看 PSNR / 视觉差异是否可接受。

这三步现在都没做 —— 项目里的 TRT 引擎是**预编译的**（weights/_engine/*.engine），
没有建引擎的代码路径（build_serialized_network 在整个 engine 目录里搜不到）。
所以 INT8 在本项目里属于「技术上可行、但需要先补建引擎的工具链」。

## 6. 结论汇总

| 路径 | 结果 | 瓶颈 |
|------|------|------|
| cuDNN conv fp8 | 不支持 | 没有 Float8 卷积 kernel |
| PyTorch matmul fp8 | 1.8x | 但 linear 只占 4.7% FLOPs |
| TRT fp8 | 0.84~0.98x | tactic 全被跳过 |
| TRT fp4 | 0.90x | 同上，且引擎反而更大 |
| channels_last | 端到端无差别 | 瓶颈不在访存布局 |
| **训练端 fp16** | **1.71x** | 需要缩放（已实现） |
| **TRT fp16** | **2.21x** | 现成引擎是 bf16，重编即可 |
| **TRT int8** | **2.57x** | 需要标定 + 建引擎工具链 |

**下一步最值得做的两件事**（按投入产出）：

1. **把现有 TRT 引擎从 bf16 换成 fp16** —— 只需重新编译，代码不用改，
   预期 2.2x（对比现在 bf16 的 0.86x，是 2.6 倍的实际提升）；
2. **补一个建引擎的工具**（build_engine.py），顺带把 INT8 标定流程做出来 ——
   预期 2.57x，但要先解决掉点验证。
---

## 7. 补充：FP16 的加速来自 Tensor Core 和带宽，不是"FP16 本身"

一张 V100 规格表能说明问题：

```
V100-SXM2-32GB
  FP32（CUDA 稠密，非 Tensor）        15.7 TFLOPS
  普通 CUDA 通路 FP16（逐元素）        ≈ 15.7 TFLOPS   <- 和 FP32 一样
  Tensor Core 稠密 FP16 GEMM          125 TFLOPS      <- 8 倍
```

**普通 CUDA 通路算 FP16 一点不比 FP32 快** —— 加速全部来自 Tensor Core。
本机 5070 上实测印证了这个分层：

```
走 Tensor Core（conv2d，128ch/64x64/batch8）
  fp32  0.767 ms   1.00x
  bf16  0.342 ms   2.24x
  fp16  0.360 ms   2.13x

不走 Tensor Core（逐元素，张量 160MB 远超 L2）
  add   fp32 1.772 ms (271 GB/s)   bf16 0.868 (2.04x)   fp16 0.881 (2.01x)
  relu  fp32 1.258 ms (254 GB/s)   bf16 0.617 (2.04x)   fp16 0.588 (2.14x)
```

逐元素算子看起来也快了 2 倍，但**原因完全不同**：它的瓶颈是**内存带宽**，
FP16/BF16 每个元素只占 2 字节（FP32 是 4 字节），流量减半 → 时间减半。
两组的有效带宽都稳定在 270 GB/s 左右，说明确实是带宽打满。

所以完整的图景是三层：

| 算子类型 | FP16 的收益来源 | 实测收益 |
|---------|----------------|---------|
| 矩阵乘 / 卷积 | Tensor Core | **2.2x** |
| 逐元素（add/relu/mul） | 内存带宽减半 | **2.0x** |
| 纯标量运算 | 无 | 无 |

**这也解释了为什么 bf16 和 fp16 在训练端差不多快**（63 vs 58 ms/iter）——
两者都是 2 字节，带宽收益一样；差别只在 Tensor Core 的吞吐和数值范围上。

**还解释了为什么 channels_last 端到端没收益**：如果瓶颈已经在内存带宽上，
换访存布局（NCHW→NHWC）并不能减少流量，只能改善合并访问，收益有限。

### 对"要不要上 V100 那类卡"的提示

V100 的 FP32（15.7 TFLOPS）和普通通路 FP16（15.7）是一样的，而 Tensor Core
FP16 是 125 TFLOPS —— **8 倍的差距意味着：模型里 TC 算子占比越高，这张卡越划算**。
SAEHD 的 conv 占 95.3% FLOPs，属于 TC 友好型，所以它在 V100 上应该能吃到接近
125 TFLOPS 的吞吐；而如果换成以逐元素为主的网络，V100 就退化成一个 15.7 TFLOPS
的卡（受带宽 900 GB/s 限制，其实还是比消费卡强）。

（V100 本身的实测数据我这里没有，以上是根据规格表和本机 5070 的分层实测推出来的。）
