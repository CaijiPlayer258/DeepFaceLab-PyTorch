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
