# 52 · 未来规划：降低「做新人脸」的训练成本

> 状态：**规划，未实现**。记录于用户提出「每做一张新脸都要重训 inter、成本太高」之后。

## 问题陈述

用户的实际工作流：已有模型训练了 405 万步（身份 A），想做身份 B。观察到的事实是
「基本上要把 inter 删掉、重建新的 code 映射」，单个人脸的训练时长和算力成本不可接受。

## 先厘清：身份住在哪

DF 架构三个模块的参数量（r416 / ae320 / e80 / d80）：

```
encoder      24,457,280   提取身份无关的通用特征（姿态/朝向/光照/五官几何）
inter        51,971,200   把特征压成 320 维 code（dense1）再展开成空间特征（dense2）
decoder_src  53,386,207   把 code 解码成「src 这个人的脸」
decoder_dst  53,386,207   同上，dst 侧
```

**身份信息在 decoder，不在 inter。** 换人只需要换 decoder，inter 的 code 空间可以复用。

「必须重训 inter」这个印象来自两个真实但可绕开的因素：

1. 现有 encoder 是**用 A 的数据训的**，特征空间偏向「重建 A 有用」，B 的图被编码成
   「像 A 的 code」——原料已被污染。
2. `id_loss_power` 默认 0，身份只能靠重建损失（MSE/DSSIM）间接磨，而重建损失不知道
   「像不像 B」，只知像素差。靠它换身份等于盲猜。

## 短期可做的（不改架构、成本低）

### ① 开身份损失（最直接）

`id_loss_power = 0.1 ~ 0.3`。ArcFace 直接给出「输出像不像目标身份」的梯度方向，
比重建损失收敛快数倍。注意：id loss 已支持跟随 `masked_training` 的遮罩
（见提交 6755b6f），背景不会参与。

### ② 部分解冻 encoder

只解冻 `down4` / `down5` / `res5`（通道 320/640/640，语义最强，约 15M / 24M 参数），
让 code 空间能向新身份迁移。配合 `lr` 提到 1e-4。

全冻 → code 空间锁死洗不动；全解 → 成本接近从头训。部分解冻是中间点。

### ③ 数据侧

新人脸不需要 4 万张。2000~3000 张覆盖姿态/表情/光照多样性的高质量对齐图即可起步。
数据质量是硬上限，训再久也补不回来。

## 长期方案：身份无关的底模（真正降边际成本）

DFL 社区的标准做法：

```
一次性投入
  用几百个不同身份的人脸数据，训 encoder + inter
  → 得到的 encoder 是「身份无关」的，对任何人的 code 都中性

之后每做一张新脸
  只训 decoder_src（几万步量级）
```

当前这个模型是「专用底模」——为 A 优化过，所以每换一个人都要付全价。
底模一旦通用，之后就是批发价。

**待办**：需要一个「多身份底模训练」的流程（数据组织、训练配置、验证标准）。

## 已确认走不通的

**渐进式分辨率（progressive resizing）**：**项目早已支持**，见 `resize_inter.py`。
（本文件早期版本误判为「没有迁移能力」，已在下文「修正」一节纠正。）

> 注：分辨率变化**不等于**架构变化——archi 类型（df-udt 等）不变，但网络张量形状全变，
> 等价于新建模型。

## 显存优化（与上述独立，但影响可开的 batch）

从日志的显存账本（r416 / batch2 / accum2 / bf16，总计 6933 MB）：

```
激活      3229 MB   47%   <- 最大头
优化器    1398 MB   20%
权重       699 MB   10%
梯度       699 MB   10%
系统       900 MB   13%
```

可做但未做：

| 手段 | 省多少 | 时间代价 | 备注 |
|---|---|---|---|
| `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | 200~400 MB | 0 | 环境变量，先试 |
| 冻结模块从优化器参数表摘除 | ~900 MB | 0 | DF 分支现在无条件包含 decoder_dst |
| `lion` 优化器 | 700 MB | 0 | 只存一阶矩，需重调 lr |
| 精细化 gradient checkpointing | ~1.5 GB | +8~12% | 只 checkpoint 大激活层 |
| 全局 gradient checkpointing | ~2 GB | +25~35% | 已有开关 |
| 8-bit 优化器（bitsandbytes） | ~1 GB | +5~15% | 需接依赖，自定义优化器要包一层 |

项目明确不做：**CPU offload**。`models_opt_on_gpu` 只记录不生效，理由见
`Model_pytorch.py:400-403`——每步 PCIe 往返 2× 参数量（1.4 GB × 2），
按 PCIe 4.0 x16 约 25 GB/s 算是 110 ms/step，比当前 130 ms/iter 还长。

---

## 补充：权重迁移（model surgery）—— 用户提出的思路

> 用户观察：「每个参数都可以改，就是有代价地改。例如改分辨率需要重映射 inter，
> 有损转换但保留大部分信息。编码器和解码器这俩大部分卷积的，应该也可以修改维度，
> 并且应该可以继承部分信息。」

**这个判断被代码结构完全证实。**

### 形状依赖关系（实测自 Model_pytorch.py:1003-1011）

```python
self.encoder     = Encoder(in_ch=3, e_ch=e_dims)                 # 构造不接收 resolution
encoder_out_ch   = e_ch*8 * (res//32)**2                         # 只有这里依赖 res
self.inter       = Inter(in_ch=encoder_out_ch, ae_ch, ae_out_ch)
self.decoder_src = Decoder(in_ch=inter_out_ch, d_ch, d_mask_ch)  # 构造不接收 resolution
```

| 模块 | 改分辨率 | 改通道维度 |
|---|---|---|
| encoder | **100% 直接复制**（conv 形状只取决于 e_dims） | Net2Wider 可迁移 |
| decoder | **100% 直接复制**（只取决于 d_dims / in_ch） | Net2Wider 可迁移 |
| inter | **需要重映射**（dense1.in 与 dense2.out 都含 lowest²） | Net2Wider + 重映射 |

### A. 分辨率迁移（只动 inter 的两个 dense）

`lowest = res // 32`（df 系列带 d），`C = e_ch * 8`。展平维度里含着空间网格：

```python
# dense1: (in_old, ae_ch) -> (in_new, ae_ch)
W = W.reshape(lowest_old, lowest_old, C, ae_ch)
W = F.interpolate(W, size=(lowest_new, lowest_new), mode="bilinear")
W = W.reshape(lowest_new * lowest_new * C, ae_ch)

# dense2: (ae_ch, out_old) -> (ae_ch, out_new)
W = W.reshape(ae_ch, lowest_old, lowest_old, ae_out_ch)
W = F.interpolate(W, size=(lowest_new, lowest_new), mode="bilinear")
W = W.reshape(ae_ch, lowest_new * lowest_new * ae_out_ch)
```

这是**空间重采样**（feature map 从 13x13 重采样到 16x16），不是随机初始化，
所以能保留大部分结构信息。

**验证指标**：旧模型与迁移后模型跑同一张图，比较 `src_code` 的余弦相似度。

- `> 0.9` 迁移成立
- `< 0.5` 映射写错了

### B. 通道维度迁移（Net2WiderNet，Chen et al. 2015）

**加宽**（e_dims 80 -> 96）**函数等价、无损**：

```
conv1: (80, 3, 5, 5) -> (96, 3, 5, 5)
  新增 16 个通道从已有 80 个里挑 16 个复制
conv2: (80, 80, 3, 3) -> (96, 96, 3, 3)
  对应输入通道的权重 / n_copies   # 保持输出幅度
```

加宽后新通道初始重复，但梯度会让它们分化，实际能学到新内容。

**缩窄**（96 -> 80）有损：按通道重要性（L2 范数 / 对输出的贡献）选保留，
或用 SVD 低秩投影保留主要子空间。

### C. 对「做新人脸」成本的意义

迁移工具做出来之后，流程变成：

```
从通用底模（256 或 416）出发
  -> 改到目标分辨率：encoder/decoder 直接复制，inter 空间插值（几分钟，无需训练）
  -> 改维度：Net2Wider（几分钟）
  -> 只训 decoder_src（几万步量级）
```

而不是「重建 inter（52M 参数）从零训练」。

**待办**：

- [ ] `tools/model_surgery/resize.py` —— inter 的空间重采样迁移
- [ ] `tools/model_surgery/widen.py` —— Net2Wider / SVD 缩窄
- [ ] 迁移后的自动验证（src_code 余弦相似度 + 一次 forward 的 loss 对比）
- [ ] 迁移工具要处理 4.1 的自定义 `.pth` 格式（`param_N.npy` 打包，不是 torch.save）

---

## 修正：分辨率迁移**已经实现**（本文件早期版本写错了）

> 本文件前面写过「项目没有权重迁移能力，`resize` 只用于预览图」「渐进式分辨率走不通」
> —— **这两句都是错的**。分辨率迁移早已实现并在生产使用：
> `app/engine/models/Model_SAEHD/resize_inter.py`（1000+ 行）。

### 实际实现（比简单插值精细得多）

```
方法（默认 blend）
  blend     0.5·lanczos + 0.5·pinv（部分逆滤波；降采样时 pinv 用 area 抗混叠）★默认
  pinv      保泛函伪逆：升 L(LᵀL+λI)⁻¹ / 降 (LLᵀ+λI)⁻¹L
  lanczos   Lanczos-3 插值
  bicubic   Catmull-Rom（旧默认，稳但糊）
  bilinear  三角核（兼容旧行为）
```

数学依据（文件头原文）：换分辨率后 `f' ≈ (L⊗L)f`，要保持 `⟨W,f⟩` 需要
`(L⊗L)ᵀW' = W`；单纯插值只给了 `(L⊗L)W`，缺逆滤波；全量逆滤波又过锐，
所以取一半即为 blend。

实测（416→448，XSegLite 遮罩内 PSNR/SSIM）：`bicubic 23.41/0.834`，`blend 26.27/0.897`。

其它工程细节：网格按引擎真实的 flatten/reshape_4D 语义解析（通道优先），
`enc = res//16`（-t 时 `res//32`）、`low = res//32`；dense1 按 enc 网格、dense2 按 low 网格；
备份 `.bak.<时间戳>` → 临时文件 → 校验 → `os.replace`；任一步失败整体回滚；
dat 只改 `options["resolution"]` 并追加只读的 `_resize_history` 审计。

**Encoder / Decoder 与分辨率无关，权重原样复用。**

---

## 补充二：decoder 维度渐进（d_dims 小 → 大）

> 用户提议：「解码器维度越大，要重建它就越难……能否在解码器维度上动手脚，
> 例如先小的维度值训练一下，然后再大维度？」

**技术上成立**，理由三条：

**① Net2Wider 加宽是函数等价的**

```
d_dims 32 -> 80：新增 48 个通道从已有 32 个里复制，
                 下一层对应的输入权重 / n_copies（保持输出幅度）
```

加宽瞬间网络输出不变 —— 小维度学到的东西原样保留，不需要重学。

**② 身份主体是低频形状，小维度学得到**

`d_dims` 主要决定细节能力（纹理/发丝/皮肤质感），而「这是谁」主要取决于
脸型骨相与五官比例（低频）。所以「小维度学基本长相 → 加宽学细节」的顺序合理。

**③ 加速来自每步时间（decoder 参数 ∝ d_dims²）**

```
d_dims=80   -> 53.4 M
d_dims=40   -> ~13.4 M
d_dims=32   ->  ~8.5 M
```

每步快 4~6 倍。若 70% 的步能在小维度跑，总时长可减半以上。

### 两个必须先说清的风险

**风险 1：小维度可能到不了足够的身份保真度。**
低频形状能学到，但「像不像」常常依赖细节。若小维度阶段 loss 卡住，说明撞容量上限，
加宽要补的可能比省下的还多。

**风险 2：加宽后新通道是重复的，需要时间分化。**
Net2Wider 让新通道与其源通道拿到相同梯度，会一直重复直到噪声把它们推开。
分化期多长**没有实测数据**。

### 最小验证方案（成本低，本会话无法执行）

```
同一起点、同一份数据
A 组：d_dims=80 直接训，跑到 loss 到 X，记总墙钟时间 Ta
B 组：d_dims=32 训到某点，Net2Wider 加宽到 80，继续训到 loss 到 X，记 Tb

判据：Tb < 0.7 * Ta 才算真赚
```

### 优先级判断

「小维度→加宽」是**工程优化**（省每步时间），`id_loss` 是**信息量优化**（给出身份梯度）。
后者通常先见效，且零成本（改一个选项）。建议先开 id_loss 观察，再考虑维度渐进。

### 待办

- [ ] `tools/model_surgery/widen.py` —— decoder 的 Net2Wider（含 `n_copies` 缩放）
- [ ] 加宽后「分化期」实测：记录新通道与原通道的权重距离随步数变化
- [ ] A/B 对比脚本（小维度→加宽 vs 直接大维度），输出墙钟时间
- [ ] 缩窄方向（SVD 低秩投影）—— 用于「大模型 → 小模型」分发
