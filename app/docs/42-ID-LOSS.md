# 42 · 身份损失（Identity Loss）实验记录

> 一次完整的 A/B/C/D/E 五组对照，回答三个问题：ID loss 能不能加速成像、大权重小权重的差别、重建主导还是 ID 主导。
> 结论先行：**能，但要看「成像」指像素还是结构；只加在重建路径、权重 0.15 是安全区。**

---

## 一、动机：SAEHD 有一条从没被训练过的路径

df 架构的训练只保证两件事：

```
decoder_src(src_code) = src      # 重建
decoder_dst(dst_code) = dst      # 目标重建
```

但**换脸实际用的是第三条**：

```
decoder_src(dst_code)            # ← 这条路径在训练里没有任何 loss
```

它只在 `face_style_power` / `bg_style_power` 非零时才会被算（默认都是 0）。也就是说：**换脸质量一直靠 `inter` 把 src_code / dst_code 放进同一个空间来"顺带"泛化**。这也解释了 `true_face_power`、`face_style_power` 这些开关为什么存在。

所以给这条路径加身份约束，理论上能直接压 identity leak。

---

## 二、实现

### 可微的 ArcFace

`onnxruntime` 不能反传，所以用 `onnx2torch` 把 `weights/arcface_mbf.onnx` 转成 torch 模块：

```python
proto = onnx.load(path)
proto = shape_inference.infer_shapes(proto)
m = onnx2torch.convert(proto)       # 必须传 ModelProto，传路径会 PermissionError
m.eval(); 冻结参数
```

实测与 ORT **逐位一致**：cos = 1.000000、max|Δ| = 0。

### 预处理（必须与 `face_embedder.py` 同口径）

```python
y = x.float().clamp(0, 1)                              # 训练是 bf16，这里转 fp32
y = F.interpolate(y, (112, 112), "bilinear")           # SAEHD 256 → ArcFace 112
y = y[:, [2, 1, 0], :, :] * 2.0 - 1.0                  # BGR→RGB, [0,1]→[-1,1]
e = F.normalize(m(y), dim=1)
```

### 损失

```python
L_id = 1 - cos(E(pred), E(target_src))     # target 的 embedding 用 no_grad
```

加到 `src_loss` 上。两条可选路径（`DFL_ID_LOSS_MODE`）：

| mode | 加到哪 | 说明 |
|---|---|---|
| `recon` | 只 `pred_src_src` | 不多跑 decoder 前向，安全 |
| `both`  | `pred_src_src` + `pred_src_dst` | 直接约束换脸路径 —— **会塌**，见 §五 |

开关：`DFL_ID_LOSS_W`（权重，默认 0 = 与原来逐位一致）、`DFL_ID_LOSS_MODE`（默认 `both`）。

---

## 三、实验配置

五组，同数据、同参数、同 10000 iter，唯一变量是 ID loss 的来源与权重：

| 组 | 路径 | 权重 |
|---|---|---|
| **A** | 无 | 0（基线） |
| **B** | both | 1.0 |
| **C** | both | 0.15 |
| **D** | recon | 0.15 |
| **E** | recon | 1.0 |

模型：256 / `df-ud` / ae128 / e64 / d64 / mask16 / bs2 / adam 5e-5。
数据：`data_src/aligned` 4562 张 + `data_dst/aligned` 抽取 3000 张（硬链接子集，只为省扫描时间）。
评估：固定 hold-out 8 张 src + 8 张 dst，`decoder_src(inter(encoder(x)))` 前向，CPU。

---

## 四、指标说明（**读表前必须先看这一节**）

| 指标 | 含义 | 陷阱 |
|---|---|---|
| `PSNR` | 与 target 的像素保真 | **偏爱平滑的平均色**，模型越糊它可能越高 |
| `锐度` | Laplacian 方差（真实脸 579） | 塌陷时也可能很高（高频噪声） |
| `within` | 单张图的对比度 | 塌陷时会很低（灰板） |
| **`across`** | **同一检查点上「不同输入之间的输出差异」** | **塌陷的唯一可靠判据：真实脸 24，塌了趋近 0** |
| `cos(ss,src)` | 重建输出的身份余弦 | 塌陷时会虚高（常数脸对任何 src 都给 ~0.48） |

**只看 ArcFace cos 会被骗**：B 组的 `cos(ds,src)=0.45` 看起来比 A 的 0.22 好一倍，实际上是因为它输出一张恒定的平均脸，而 ArcFace 对任何真实脸都给 0.48（对照：纯灰 0.09 / 纯白 0.13 / 随机噪声 0.11）。

---

## 五、数据

| iter | 组 | PSNR | 锐度 | within | **across** | cos(ss,src) | cos(ds,src) |
|---|---|---|---|---|---|---|---|
| 100 | A | 11.86 | 14.4 | 15.3 | 0.3 | 0.131 | 0.120 |
| 100 | D | 12.36 | 19.6 | 3.0 | 0.3 | 0.449 | 0.443 |
| 100 | E | 12.37 | 66.4 | 2.8 | 0.5 | 0.299 | 0.292 |
| 1000 | **A** | **13.48** | 9.6 | 26.0 | **2.4** | 0.291 | 0.289 |
| 1000 | D | 13.21 | 16.5 | 24.9 | 1.3 | 0.419 | 0.391 |
| 1000 | E | 12.30 | 30.1 | 7.6 | 0.5 | 0.471 | 0.418 |
| 1000 | C | 12.65 | 31.8 | 16.6 | 0.6 | 0.403 | 0.388 |
| 1000 | B | 12.27 | 52.6 | 5.2 | 0.4 | 0.406 | 0.384 |
| 2000 | **A** | 13.62 | 7.7 | 30.9 | **5.8** | 0.250 | 0.220 |
| 2000 | D | 13.16 | 15.2 | 27.9 | **3.4** | 0.468 | 0.376 |
| 2000 | E | 12.57 | 35.7 | 12.2 | 0.7 | 0.437 | 0.373 |
| 2000 | C | 13.12 | 28.6 | 18.2 | 0.9 | 0.432 | 0.412 |
| 2000 | B | 12.19 | 43.7 | 6.6 | 0.3 | 0.433 | 0.407 |
| 5000 | A | 13.60 | **5.9** | 32.6 | **7.5** | 0.263 | 0.174 |
| 5000 | D | 12.84 | 17.2 | 32.8 | 5.9 | 0.437 | 0.309 |
| 5000 | E | 13.11 | 41.1 | 19.1 | 1.1 | 0.488 | 0.404 |
| 10000 | **A** | **14.21** | **5.5** | 32.7 | **7.7** | 0.233 | 0.216 |
| 10000 | **D** | 13.08 | 25.6 | 31.5 | **6.2** | 0.445 | 0.340 |
| 10000 | **E** | 13.69 | **47.1** | 26.1 | **2.5** | **0.523** | **0.367** |
| 10000 | B | 12.11 | 42.2 | 13.2 | **0.4** 塌 | 0.485 | 0.450（假） |

曲线图与对比图见实验目录（见 §九）。

---

## 六、三个结论

### 1. ID loss 让「结构」成形快两个数量级，但让「像素」更慢

| | 达到 PSNR 13.5 | 达到锐度 20 |
|---|---|---|
| A 无 ID | **1000 iter** | 100 iter 后再没到过 |
| D recon 0.15 | 从没到（峰值 13.21） | **100 iter** |
| E recon 1.0 | 10000 iter | **100 iter** |

**最重要的发现不是 D/E 涨了，而是 A 在跌**：

```
A 的锐度：14.4 → 9.6 → 7.7 → 5.9 → 5.5     （单调下降，掉了 62%）
D 的锐度：19.6 → 16.5 → 15.2 → 17.2 → 25.6  （一路涨）
E 的锐度：66.4 → 30.1 → 35.7 → 41.1 → 47.1  （始终最高）
```

**无 ID 训练在前 10000 iter 一直在往「平均脸」收敛**——DSSIM/MSE 的最优解就是抹平细节。ID loss 真正的作用是**阻止这种退化**，这比「提高身份准确度」更本质。

### 2. 大权重 = 先塌后爬，爬出来之后反超

| | across@1k | across@2k | across@5k | across@10k | 锐度@10k | 身份@10k | PSNR@10k |
|---|---|---|---|---|---|---|---|
| D **w=0.15** | **1.3** | **3.4** | **5.9** | **6.2** | 25.6 | 0.445 | 13.08 |
| E **w=1.0** | 0.5 | 0.7 | 1.1 | 2.5 | **47.1** | **0.523** | **13.69** |

大权重在前 2000 iter 被 ID 项拽进塌陷区，5000 才开始爬，10000 刚过线（across 2.5）。但**爬出来之后各项反超**：锐度 1.8×、身份 1.18×、PSNR 也追上了。代价是 `across` 只有 2.5（A 是 7.7）——**输出同质化严重**。

### 3. 重建主导 vs ID 主导

| 想优化什么 | 选谁 |
|---|---|
| 视觉清晰度 / 尽快看到一张脸 | **ID 主导（w=0.5~1.0）**，接受同质化 |
| 训练稳定、不塌、PSNR 好 | 重建主导（w=0.1~0.2） |
| 换脸身份相似度 | ID 主导（0.523 vs A 的 0.233） |

---

## 七、mode collapse：为什么绝对不能加在换脸路径

**C 和 D 权重相同（0.15），唯一差别是路径，结果一个塌一个不塌：**

| | across@2000 |
|---|---|
| C（both，含 `pred_src_dst`） | **0.9** 塌 |
| D（recon，只有 `pred_src_src`） | **3.4** 不塌 |

原因：

```
L_id = w · (1 − cos(E(G_θ(c)), e*))        e* = E(target_src)，对所有样本是同一个常数
```

这个式子只要求「输出落在 `e*` 的相似锥里」，**完全不要求输出依赖输入 c**。锥里最便宜的解就是**一张恒定的平均脸**——对任何 c 都输出它，cos 稳定 0.48，还省掉整个「学 c→图」的任务。

那为什么重建路径不会塌？因为 `pred_src_src` 同时被 dssim 死死绑在 `target_src` 上，c 一变输出必须变。而**换脸路径的输入是一个陌生的 dst，没有任何像素项锚住它**，一旦发现「无视它、输出常数」最省力，立刻塌。

**这就是为什么 `C:` 那个组合是毒药，而 D 不是。**

要约束换脸路径，只有一条安全路：**配对样本的像素损失**（需要 `(src, dst)` 同一个人的配对数据），不是 ID 余弦。

---

## 八、推荐配方

```
DFL_ID_LOSS_MODE = recon        # 永远只加重建路径
DFL_ID_LOSS_W    = 0.15         # 安全区；0.3 是上限
warmup           = 2000 iter    # 前 2000 不加，避开塌陷期（待验证）
```

预期收益：锐度 4.7× 于基线、身份 1.9×、PSNR 代价 -1.1 dB、多样性 -20%。

若目标是「最终质量」而非「稳定」：`w=1.0` + 至少 3~5 万 iter，但要接受输出同质化。

---

## 九、复现

```bat
:: 建模型（256 / df-ud / ae128 / e64 / d64 / mask16），改 dat 的 target_iter
:: 跑（D 组 = 只重建 + w0.15）
set DFL_ID_LOSS_W=0.15
set DFL_ID_LOSS_MODE=recon
runtime\unified\python.exe app\engine\main.py train ^
  --training-data-src-dir workspace\data_src\aligned ^
  --training-data-dst-dir workspace\_idloss_dst ^
  --model-dir workspace\model --model SAEHD ^
  --force-model-name _ablD_SAEHD --no-preview --silent-start --webui-port 6784
```

评估脚本（一次进程只加载一个模型，否则 `io.input_skip_pending()` 会 WinError 6）：

```bat
workspace\_idloss_exp\eval_one.py      :: EVAL_TAG / EVAL_ITER
workspace\_idloss_exp\metrics_full.py  :: PSNR / 锐度 / within / across
workspace\_idloss_exp\plot_curves.py   :: 三条曲线
```

---

## 十、坑（写下来避免重复踩）

1. **crash_threshold 会吞掉保存**：loss 超过阈值时 `save()` 直接 return，target_iter 到了也拿不到权重（第一次跑 100 iter 就只有 preview.jpg 没有 .pth）。实验里必须设 `crash_threshold = 0`。
2. **`--training-data-*-dir` 要指到 `aligned/` 子目录**，指 `data_src` 本身会「扫描完成: 0 个文件」。
3. **onx2torch 传路径会 PermissionError**（它把 shape inference 结果写进当前目录的临时文件），必须传 ModelProto。
4. **同一个进程不能连加载两个模型**：`ModelBase.__init__` 的 `io.input_skip_pending()` 每次都 `os.fdopen(sys.stdin.fileno())`，第二次 WinError 6。一个进程一个模型。
5. **Laplacian 不吃 float32 源 + CV_64F 目标**，算锐度前先转 uint8。
6. **评估必须看 `across`**，只看 ArcFace cos 会被常数偏置骗（B 组 0.45 是假的）。
