# 57 · 不重建架构把 AE 开大（Net2WiderNet）

> 一句话：`Inter` 是**纯线性**的，所以 Net2WiderNet 在 `ae_dims` 上能做到
> **前向误差 4e-7（fp32 极限）**，而不是论文里那种带非线性补偿的近似。
> 关键细节：jitter 必须加在 **`dense2`（输出侧）**，加在 `dense1` 上毫无作用。

---

## 1. 为什么需要这个

`ae_dims` 是 SAEHD 的瓶颈宽度。它的值同时是 `inter.dense1` 的**输出宽度**和
`inter.dense2` 的**输入宽度**（`DeepFakeArchi.py:298-299`）：

```python
self.dense1 = nn.Dense(in_ch,  ae_ch, ...)                     # (ae_ch, in_ch)
self.dense2 = nn.Dense(ae_ch,  res² · ae_out_ch, ...)          # (out,   ae_ch)
```

直接改 `ae_dims` 会让这两个矩阵形状变化 → 旧权重加载不上 → 只能从头训。
而 430 万步的重建结果不该为了加宽瓶颈白扔。

---

## 2. 四篇论文

| 论文 | 用途 |
|---|---|
| **Net2Net: Accelerating Learning via Knowledge Transfer**（[arXiv:1511.05641](https://arxiv.org/abs/1511.05641)） | **Net2WiderNet** 原始算法，本文公式出处 |
| **Developing Autoencoder: Incremental Bottleneck Expansion Leads to an Informed Latent Space**（[PMLR v308](https://raw.githubusercontent.com/mlresearch/v308/main/assets/kong26a/kong26a.pdf)） | 直接讲 AE 瓶颈增量扩展 |
| **Towards a More Complete Theory of Function Preserving Transforms**（[arXiv:2410.11038](https://arxiv.org/abs/2410.11038)） | 函数保持的严格条件 |
| **The Neuron Addition Problem: A Survey on Growing Neural Networks** | 神经元增长方法综述 |

---

## 3. Net2WiderNet 的算法（论文原文）

```
g: {1..q} → {1..n}    j ≤ n 时 g(j) = j；j > n 时从 {1..n} 随机采样
U^(i)_{k,j}   = W^(i)_{k, g(j)}                                 ← 输入端复制第 g(j) 列
U^(i+1)_{j,h} = (1 / |{x | g(x) = g(j)}|) · W^(i+1)_{g(j), h}   ← 输出端除以复制份数
```

论文原话：*"This outgoing weight must also be divided by 2 to compensate for the
replication"*，以及 *"we would add a small amount of noise to break symmetry after
the replication"*。

---

## 4. 为什么在 DFL 这里是严格保持，不是近似

论文那步「除以复制份数」是为了补偿**非线性**（ReLU 复制后输出翻倍）。而我们的
`Inter` 中间没有任何激活 —— `Dense.forward` 只有 `F.linear` + bias
（`Dense.py:82-96`，`maxout_ch=1`、`use_wscale=False` 时）：

```python
# DeepFakeArchi.py:303-307
x = self.dense1(x)      # W1·x + b1
x = self.dense2(x)      # W2·h + b2
```

整条 Inter 是 `y = W2·W1·x + W2·b1 + b2`。扩到 `ae'`，新增单元 k 复制自 j，
`c_j` = j 被复制的总份数（含自己）：

```
W1'[k]   = W1[j]
b1'[k]   = b1[j]
W2'[:,k] = W2[:,j] / c_j
W2'[:,j] = W2[:,j] / c_j        ← 旧列也要除

Σ_k W2'[:,k]·h'[k]
  = Σ_j (W2[:,j]/c_j)·h[j] + Σ_j (c_j-1)·(W2[:,j]/c_j)·h[j]
  = Σ_j W2[:,j]·h[j]              ← 原样返回
```

---

## 5. 实测（合成矩阵 512→256→2000，扩到 512）

| j1 (dense1) | j2 (dense2) | max\|dy\| | 相对误差 | 新增行与源行梯度相同 |
|---|---|---|---|---|
| 0 | 0 | 9.2e-07 | **4.1e-07** | **256/256** ← 对称锁死 |
| 1e-3 | 0 | 8.8e-04 | 3.9e-04 | 256/256 ← **jitter 无用** |
| **0** | **1e-3** | **8.5e-04** | **3.8e-04** | **0/256** ← 最优 |
| 1e-3 | 1e-3 | 1.25e-03 | 5.5e-04 | 0/256 |
| 1e-3 | 1e-2 | 8.50e-03 | 3.8e-03 | 0/256 |

**`j1=0, j2=1e-3` 是最优**：误差最小且对称全破。

### ★ jitter 必须加在 dense2 上

这是个非直觉的点，论文没写清楚。原因是梯度形式：

```
∂L/∂W1[k] = W2'[:,k]ᵀ · ∂L/∂y
```

**只由 `W2'` 的列决定**。复制之后所有新列完全相同 → 新行的梯度必然完全相同 →
不管 `W1'` 怎么抖，梯度都是同一个值，这批单元会永远同步、等于没加宽。

把 jitter 加在 `W2'` 的新列上，梯度立刻分化（实测 0/256）。

---

## 6. 落地骨架

```python
def widen_inter(inter, new_ae, jitter=1e-3, seed=0):
    """把 Inter 的瓶颈 ae → new_ae。前向误差 ~4e-4 相对，对称已打破。"""
    d1, d2 = inter.dense1, inter.dense2
    old = d1.out_ch
    extra = new_ae - old
    g = torch.Generator().manual_seed(seed)

    W1, b1 = d1.weight.data, d1.bias.data      # (ae, in_ch), (ae,)
    W2, b2 = d2.weight.data, d2.bias.data      # (out, ae),  (out,)

    src = torch.randint(0, old, (extra,), generator=g)
    cnt = torch.ones(old)
    cnt.scatter_add_(0, src, torch.ones(extra))

    # 输入端：纯复制。jitter 加在这里没有意义（见 §5）
    d1.weight.data = torch.cat([W1, W1[src]], 0)
    d1.bias.data   = torch.cat([b1, b1[src]], 0)

    # 输出端：旧列除以 cnt，新列 = 复制后除以 cnt 再抖 ← jitter 只能加在这
    newc = W2[:, src] / cnt[src].unsqueeze(0)
    newc = newc * (1 + jitter * torch.randn(newc.shape, generator=g))
    d2.weight.data = torch.cat([W2 / cnt.unsqueeze(0), newc], 1)
    # d2.bias 不动：out_ch 没变
```

---

## 7. 三个必须处理的点

### 7.1 LIAE 要扩两个 inter

`Model_pytorch.py:1043-1044`：

```python
self.inter_AB = Inter(in_ch=encoder_out_ch, ae_ch=ae_dims, ae_out_ch=ae_dims * 2)
self.inter_B  = Inter(in_ch=encoder_out_ch, ae_ch=ae_dims, ae_out_ch=ae_dims * 2)
```

两个的 `dense1` 输出宽度都得跟上，否则 decoder 接不上。DF 只有一个 `inter`。

### 7.2 优化器状态必须重建

`src_dst_opt` 里 `m/v` 是按参数形状存的，`dense1.weight` 从 `(ae, in_ch)`
变成 `(new_ae, in_ch)` 之后对不上。两条路：

- **最省事**：`reset_state()`（Adam 重新预热 ~200 步，重建损失那边影响很小）
- **更平滑**：按同样规则扩展 `m/v` —— 新增行复制源行、**旧行不除**（矩不是权重）

### 7.3 dat 里的 ae_dims 要同步

`options['ae_dims']` 不改的话，下次加载会用旧值重建模型 → 形状不匹配。
改完必须同时更新 `_data.dat`，并让 `.opt_cache.json` 失效。

---

## 8. 建议的操作顺序

1. 停训练、备份 `{name}_SAEHD_{data.dat, inter.pth, src_dst_opt.pth}`
2. 在**临时目录**复制一份，跑扩展 + 前向逐位比对（确认零误差）
3. 确认无误再改真模型
4. 首次启动看 `loss` 是否回到扩展前的水平（应该几乎不变）
5. 训几百步观察瓶颈利用率 —— 如果新增单元长期不动，加大 jitter
