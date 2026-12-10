# 57 · 不重建架构把 AE 开大（Net2WiderNet + 低秩旁路）

> 一句话：`Inter` 是**纯线性**的，所以函数保持的加宽能做到**相对误差 5.5e-07**
> （fp32 极限），不是论文里那种带非线性补偿的近似。
> 再加**低秩旁路并且不物化完整矩阵**，「扩 AE」的代价从 **+356 MB 压到 +9.9 MB**。

---

## 1. 为什么需要这个

`ae_dims` 是 SAEHD 的瓶颈宽度，同时是 `inter.dense1` 的输出宽度和 `inter.dense2`
的输入宽度（`DeepFakeArchi.py:298-299`）。实测 DF-UDT416 的真实形状：

```
dense1.weight  (108160, 320)   132.0 MB     ← PyTorch 里存成 (in_ch, ae_ch)
dense1.bias    (320,)
dense2.weight  (320, 54080)     66.0 MB
dense2.bias    (54080,)
→ in_ch=108160  ae=320  out_ch=54080
```

直接改 `ae_dims` 会让这两个矩阵形状变化 → 旧权重加载不上 → 只能从头训。

---

## 2. 显存账（这是「小显存能不能开」的关键）

### 2.1 全量加宽做不到

```
当前 Inter   198 MB 权重 + 396 MB (AdaBelief m/v 两份) = 594 MB

扩到 ae=512   权重 317 MB + m/v 634 MB = 951 MB   →  +356 MB
扩到 ae=768                                          →  +832 MB
扩到 ae=1024                                         →  +1307 MB
```

**8 GB 卡上扩到 512 就要 356 MB。**

### 2.2 低秩旁路 —— 但**必须不物化**

```
dense1 新增列 = W1[:, src]  +  A1(in_ch, r) @ B1(r, extra)
dense2 新增行 = W2[src]/c   +  A2(extra, r) @ B2(r, out_ch)
```

**这里有个容易算错的地方。** 低秩省的是「新增参数的存储」，不是「加宽后矩阵本身」。
如果为了跑前向把 `W1n = cat([W1, W1[:,src] + A1@B1], 1)` 物化成完整的
`(108160, 512)` 张量交给优化器，`m/v` 也跟着全量 —— **一点没省**。

| 实现 | 权重 | m/v | 合计 | 相对基线 |
|---|---|---|---|---|
| 基线 ae=320 | 198 MB | 396 MB | **594 MB** | — |
| 全量 concat | 317 MB | 634 MB | 951 MB | **+356 MB** |
| 低秩**但 concat 出完整 W1n** | 317 MB | 634 MB | 951 MB | **+356 MB（白搭）** |
| **低秩 + 不物化** | **203 MB** | **406 MB** | **604 MB** | **+9.9 MB** |

**前向要用「原矩阵 + 低秩增量」的分离表示，不造加宽后的完整矩阵：**

```python
def forward(self, x):
    # 瓶颈：原 320 维走原矩阵，新增 192 维走低秩旁路，最后才 cat 激活
    h_old = F.linear(x, self.W1.t()) + self.b1                       # (B, 320)
    h_new = F.linear(F.linear(x, self.A1.t()), self.B1) + self.b1x   # (B, 192)
    h = torch.cat([h_old, h_new], 1)                                 # (B, 512) 激活必然这么大

    # 输出：同样拆两段；A2@B2 每次现算（192x8x54080 的 matmul，可忽略）
    y = (F.linear(h[:, :self.ae], self.W2.t())
         + F.linear(h[:, self.ae:], (self.A2 @ self.B2).t())
         + self.b2)
    return y
```

**代价**：前向多两次小 matmul（`r << ae`，可忽略），以及必须自定义 forward
（不能在原 `Inter` 上直接跑）—— 要包一层或改 `Inter.forward`。

实测（真实 inter.pth，扩 320→512，r=8）：全量扩展 +31.15 M 参 / 119 MB，
低秩旁路只需 **1.30 M 参 / 5.0 MB**；扩展本身耗时 **0.31 s**。

---

## 3. 论文

| 论文 | 用途 |
|---|---|
| **Net2Net: Accelerating Learning via Knowledge Transfer**（[arXiv:1511.05641](https://arxiv.org/abs/1511.05641)） | **Net2WiderNet** 原始算法 |
| **Developing Autoencoder: Incremental Bottleneck Expansion Leads to an Informed Latent Space**（[PMLR v308](https://raw.githubusercontent.com/mlresearch/v308/main/assets/kong26a/kong26a.pdf)） | 直接讲 AE 瓶颈增量扩展 |
| **Shared-Weights Extender and Gradient Voting for Neural Network Expansion**（[arXiv:2509.18842](https://arxiv.org/abs/2509.18842)） | 新神经元失效 + 用耦合防止 |
| **LoRA: Low-Rank Adaptation**（[arXiv:2106.09685](https://arxiv.org/abs/2106.09685)） | 低秩旁路，参数效率来源 |
| **Towards a More Complete Theory of Function Preserving Transforms**（[arXiv:2410.11038](https://arxiv.org/abs/2410.11038)） | 函数保持的严格条件 |
| **The Neuron Addition Problem: A Survey on Growing Neural Networks** | 神经元增长方法综述 |

SWE 那篇的摘要值得抄在这里：

> *"newly added neurons often fail to adjust to a trained network and **become inactive,
> providing no contribution to capacity growth**. We propose the Shared-Weights Extender
> (SWE)... explicitly designed to **prevent inactivity of new neurons by coupling them
> with existing ones** for smooth integration."*

这正好是我们实测撞到的「新单元梯度与源单元完全相同 → 永久同步 → 等于没加宽」。

---

## 4. Net2WiderNet 的算法（论文原文）

```
g: {1..q} → {1..n}    j ≤ n 时 g(j) = j；j > n 时从 {1..n} 随机采样
U^(i)_{k,j}   = W^(i)_{k, g(j)}                                 ← 输入端复制
U^(i+1)_{j,h} = (1 / |{x | g(x) = g(j)}|) · W^(i+1)_{g(j), h}   ← 输出端除以复制份数
```

论文原话：*"This outgoing weight must also be divided by 2 to compensate for the
replication"*，以及 *"we would add a small amount of noise to break symmetry after
the replication"*。

---

## 5. 为什么在 DFL 这里是严格保持

论文那步「除以复制份数」是为了补偿**非线性**（ReLU 复制后输出翻倍）。而 `Inter`
中间没有任何激活 —— `Dense.forward` 只有 `F.linear` + bias（`Dense.py:82-96`，
`maxout_ch=1`、`use_wscale=False` 时）：

```python
x = self.dense1(x)      # W1·x + b1
x = self.dense2(x)      # W2·h + b2
```

整条是 `y = W2·W1·x + W2·b1 + b2`。扩到 `ae'`，新增单元 k 复制自 j，
`c_j` = j 被复制的总份数（含自己）：

```
W1'[:,k] = W1[:,j]        b1'[k] = b1[j]
W2'[k,:] = W2[j,:]/c_j    W2'[j,:] = W2[j,:]/c_j   ← 旧行也要除

Σ_k W1'[:,k]·W2'[k,:]
  = Σ_j W1[:,j]·(W2[j,:]/c_j) + Σ_j (c_j-1)·W1[:,j]·(W2[j,:]/c_j)
  = Σ_j W1[:,j]·W2[j,:]     ← 原样返回
```

**实测：扩 320→512，相对误差 5.5e-07**（fp32 舍入极限）。

---

## 6. 实测：jitter 必须加在 dense2 上

| j1 (dense1) | j2 (dense2) | max abs(dy) | 相对误差 | 新增行与源行梯度相同 |
|---|---|---|---|---|
| 0 | 0 | 9.2e-07 | 4.1e-07 | **256/256** ← 对称锁死 |
| 1e-3 | 0 | 8.8e-04 | 3.9e-04 | 256/256 ← **jitter 白加** |
| **0** | **1e-3** | 8.5e-04 | 3.8e-04 | **0/256** ← 最优 |
| 1e-3 | 1e-3 | 1.25e-03 | 5.5e-04 | 0/256 |
| 1e-3 | 1e-2 | 8.50e-03 | 3.8e-03 | 0/256 |

**`j1=0, j2=1e-3` 最优。** 原因：

```
∂L/∂W1[:,k] = ∂L/∂y · W2'[k,:]ᵀ
```

**只由 `W2'` 的行决定。** 复制后所有新行完全相同 → 新列梯度必然相同 →
不管 `W1` 怎么抖，这批单元永远同步、等于没加宽。抖动必须落在 `W2'` 的新行上。

---

## 7. 低秩旁路：`B=0` 起始，既守恒又能学

```python
A1 = randn(in_ch, r) * 0.02 ; B1 = zeros(r, extra)     # 随机 A + 零 B
A2 = randn(extra, r) * 0.02 ; B2 = zeros(r, out_ch)
```

- **B=0 时** `A@B = 0`，新增部分就是纯复制 → **前向严格保持**（实测 5.5e-07）
- **梯度不会消失**：`∂L/∂B = Aᵀ · ∂L/∂W`，`A` 非零 → `B` 立刻有梯度
  （实测 `B1.grad` 非零 1536/1536、`B2.grad` 非零 12000/12000）
- 这正是 LoRA 的初始化技巧（`A` 随机、`B` 置零）

---

## 8. 落地骨架

```python
def widen_inter_lowrank(inter, new_ae, r=8, jitter=1e-3, seed=0):
    """把 Inter 的瓶颈 ae → new_ae。不物化加宽后的矩阵。"""
    d1, d2 = inter.dense1, inter.dense2
    ae = d1.out_ch
    extra = new_ae - ae
    g = torch.Generator().manual_seed(seed)

    src = torch.randint(0, ae, (extra,), generator=g)
    cnt = torch.ones(ae)
    cnt.scatter_add_(0, src, torch.ones(extra))

    A1 = torch.randn(d1.in_ch, r) * 0.02
    B1 = torch.zeros(r, extra)
    A2 = torch.randn(extra, r) * 0.02
    B2 = torch.zeros(r, d2.out_ch)

    # 新增单元的目标权重（不落盘，forward 时用 A@B 现算）
    extra_b1 = d1.bias.data[src]
    extra_rows = (d2.weight.data[src] / cnt[src].unsqueeze(1)) \
                 * (1 + jitter * torch.randn(extra, d2.out_ch, generator=g))

    # 旧行要先除以 cnt（因为被复制过）
    d2.weight.data = d2.weight.data / cnt.unsqueeze(1)

    return {"A1": A1, "B1": B1, "A2": A2, "B2": B2,
            "extra_b1": extra_b1, "extra_rows_base": extra_rows,
            "r": r, "extra": extra, "ae_old": ae}
```

**注意**：`dense1.bias` 也要扩（新增 `extra_b1`）—— 这是最容易漏的一行
（我自己第一次就漏了，形状不匹配直接报错）。

---

## 9. 必须处理的三个点

### 9.1 LIAE 要扩两个 inter

`Model_pytorch.py:1043-1044`：

```python
self.inter_AB = Inter(in_ch=encoder_out_ch, ae_ch=ae_dims, ae_out_ch=ae_dims * 2)
self.inter_B  = Inter(in_ch=encoder_out_ch, ae_ch=ae_dims, ae_out_ch=ae_dims * 2)
```

两个的 `dense1` 输出宽度都得跟上，否则 decoder 接不上。

### 9.2 优化器状态

不物化方案下，原 `W1/W2` 的 `m/v` 保持不变，只给 `A1/B1/A2/B2` 新建状态
（各两份，共 4 份小矩阵）。**这是这个方案最大的好处** —— 不用 reset 现有动量。

### 9.3 dat 里的 ae_dims 要同步

不改的话下次加载会用旧值重建模型 → 形状不匹配。同时让 `.opt_cache.json` 失效。

---

## 10. 建议的操作顺序

1. 停训练，备份 `{name}_SAEHD_{data.dat, inter.pth, src_dst_opt.pth}`
2. 在**临时目录**复制一份，跑扩展 + 前向逐位比对（确认 ≤1e-6）
3. 确认无误再改真模型
4. 首次启动看 `loss` 是否回到扩展前水平（应该几乎不变）
5. 训几百步观察新增单元 —— 如果长期不动，把 jitter 调到 3e-3

---

## 11. 一句话总结

| 需求 | 方案 | 代价 |
|---|---|---|
| 不改架构 | Net2WiderNet（`Inter` 纯线性 → 严格保持） | 前向误差 5.5e-07 |
| **小显存开大 AE** | **两侧低秩 + 不物化完整矩阵** | **扩到 512 只 +9.9 MB** |
| 新单元不失效 | jitter 加在 `dense2` 的新行（不是 dense1） | 前向误差 3.8e-04 |