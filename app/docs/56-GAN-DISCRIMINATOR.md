# 56 · GAN 判别器「不学」—— 根因与诊断

> 一句话：`d_gan` 恒等于 1.386 不是「判别器在纳什平衡」，是它的权重在加载时
> 被 `module_loader` 的兜底洗成了 `N(0, 0.02)`，输出与输入 bit 级无关。

---

## 1. 现象

界面 / 日志长这样，几千步纹丝不动：

```
[GAN] it=4326650 real=-0.0000 fake=-0.0000 gap=-0.0000 |z|max=0.00383 dz=0.00000 dzmax=0.0000 din=0.00525 dinmax=0.2670 |w|=62.4249
[GAN] it=4326700 real=-0.0000 fake=-0.0000 gap=+0.0000 |z|max=0.00381 dz=0.00000 dzmax=0.0000 din=0.00305 dinmax=0.2357 |w|=62.4247
```

关键三点：

- `dz = |D(x1) − D(x2)|` 的逐元素均值 **精确为 0**，而两个输入的 `dinmax` 有 0.2~0.4
- `|w|` 精确到 4 位不变
- `d_gan` 稳定在 `2·ln2 = 1.386294`

一个确定性的卷积网络，对差异 20%+ 的输入不可能给出逐位相同的输出 —— 这必然是
**权重状态**问题，不是训练动力学问题。

---

## 2. 根因：两层叠加

### 2.1 `ModelBase.reset_weights()` 恒返回 0

```python
# core/leras/layers/Saveable.py:542-551
layers = getattr(self, 'layers', None)
if isinstance(layers, list):
    for layer in layers:
        total += layer.reset_weights()   # ← LayerBase 根本没有这个方法
    return total
```

`LayerBase` 继承的是 `torch_nn.Module`，**不是 `Saveable`**。所以这一行抛
`AttributeError`，被 `except Exception: pass` 吞掉 —— **整个模型的重置恒返回 0，
而且完全静默**。

### 2.2 兜底把权重洗成 `std=0.02`

```python
# core/leras/module_loader.py（修复前）
def _reset_module_weights(module):
    n = int(module.reset_weights() or 0)
    if n == 0:
        for w in module.get_weights():
            if w.is_floating_point():
                w.normal_(0.0, 0.02)      # ← 硬编码
```

`0.02 × sqrt(9,698,354) = 62.28` —— 与日志里的 `|w| = 62.42` 精确吻合。

### 2.3 再乘一次 `wscale`

```python
# core/leras/layers/Conv2D.py:119-120
if self.use_wscale:
    weight = weight * self.wscale     # 0.02 ~ 0.1
```

**有效 std 掉到 ~0.0004。** 8 层 `LeakyReLU(0.2)` 累积衰减后：

```
输入差异 3.2e-03 → conv0 1.9e-04 → conv1 9.7e-06 → conv2 3.5e-07
→ conv3 8.6e-09 → conv4 1.5e-10 → conv5 2.4e-12 → center_out 1.4e-13
```

到 `center_out` 时输入项已在 fp32 底噪以下，**只剩 bias 通道** → 两次前向逐位相同。

### 2.4 为什么训练救不回来

`BCE(z,1) + BCE(z,0)` 在 `z = 0` 处取值 `2·ln2`，**而且那就是这个 loss 的全局最优**。

所以训练不会把死掉的 D 拉回来，反而会**继续往 0 压**：

| step | `d_gan` | `real/fake` | `dz` | `\|w\|` |
|---|---|---|---|---|
| 0 | 0.693161 | −0.01067 | 2.91e−11 | 62.2894 |
| 100 | 0.693147 | −0.00015 | 7.73e−12 | 62.2907 |
| 200 | 0.693147 | −0.00000 | 1.97e−11 | 62.2908 |
| 300 | 0.693147 | −0.00000 | **1.85e−12** | 62.2908 |

`dz` 在往下掉（变坏），`|w|` 200 步后完全不动（梯度被 AdaBelief 的 `eps=1e-8` 吃干净）。

### 2.5 触发条件：每次启动都发生

`GAN.pth` 不存在 → `REASON_MISSING` → `load_or_reset` → `_reset_module_weights` → 洗成 0.02。
而 `Saveable.init_weights()` 本身是 `pass`（`Saveable.py:723-725`），MISSING 分支也不打 WARN。

**于是每一轮：build 时 `|w|=3113.2`（正确）→ 加载失败 → 洗成 `|w|=62.4` → 整个训练期死着。**

**死状态还会被存进 `GAN.pth`**，下次重启照常加载（形状全对）—— 所以删了 `.pth` 下次启动又重演一遍。

---

## 3. 指纹：怎么一眼认出这种状态

```
_sp16_SAEHD_GAN.pth   每个 3×3 kernel 的 std 恰好 0.0200
New416_SAEHD_GAN.pth  |w| = 67.79
DF-UDT416（坏）        |w| = 62.42     正确值 3113.2     比值 1/50
```

`std` 在 `[0.5, 2.0]` 之外、`|w|` 在 60~90 量级，就是被洗过。

---

## 4. 修复（三层）

| 层 | 位置 | 做什么 |
|---|---|---|
| 1 | `layers/LayerBase.py` **新增** `reset_weights()` | 就地重建：记旧 Parameter → `build_weights()` 拿正确分布 → copy 回旧对象 → 属性指回旧对象（优化器引用不失效）。这样 `ModelBase.reset_weights()` 返回 32 而不是 0，兜底根本不触发 |
| 2 | `module_loader._rebuild_by_layers()` **新增** | 万一还是 0，逐层调 `build_weights()`，保住每层自己的初始化分布（wscale → `normal_(std=1)`，其余 → xavier）。最后一层兜底的 `0.02` 改成 `1.0` |
| 3 | `module_loader.check_weight_scale()` **新增** | 检查所有 `use_wscale` 层的 kernel std 是否在 `[0.5, 2.0]`，加载坏档能立刻发现 |

实测：

```
fresh           |w| = 3114.02
洗成 0.02       |w| =   62.28      ← 精确复现日志里的 62.42
reset 后 n=32   |w| = 3112.44      ← 修复生效
参数对象身份不变 : True            ← 优化器引用不失效
```

---

## 5. 排查过程中被推翻的假设（别重走）

| 假设 | 推翻依据 |
|---|---|
| 需要开 `random_warp` | iperov 的帮助文本明确写 *"Enable it only when ... random_warp(off)"* —— **GAN 本来就是给 warp 关闭后的模型用的** |
| `detach()` 切断梯度 | 已修，但修完还是 1.386 |
| 梯度累积把 G 的污染攒进 D | 已修（G backward 期间 `requires_grad_(False)`），还是 1.386 |
| `torch.clamp(logit, ±20)` | 已移除 |
| `use_wscale` 没传到 conv | 自检行证明 `conv=4(wscale 4)`、构建时 `|w|=3113.2` |
| 旧 checkpoint 覆盖了新初始化 | 删干净了，加载后还是 62.42 |
| 对称鞍点（两路梯度抵消） | 实测 `|g|=0.153`、32/32 张量有梯度、`maxdW ≈ lr` —— 更新是生效的 |
| `precision` 静默跳过 step | fp32 路径无跳过分支（`precision.py:403` 无条件 `opt.step()`） |
| `clipnorm` 吃掉梯度 | 梯度范数 0.15 ≪ `clipnorm=1.0`，从不进裁剪分支 |
| `gan_patch_size` 太小导致下采样抹平细节 | 改成 24 提高分辨率后，问题依旧 |

**教训：不要用 `|w|` 或 `std` 判断「有没有在更新」。** 实测 150 步里逐元素
`|ΔW|rms` 已到 8.9e-5、符号翻转率 0.00%，但 L2 范数只动 0.0009 ——
位移与权重向量近似正交，范数看不出来。

---

## 6. 诊断怎么读

每 50 步两行：

```
[GAN]   it=... real=... fake=... gap=... |z|max=... dz=1.234e-03 dzmax=4.5e-02 din=... dinmax=... gain=... std=1.0129 |w|=3113.7
[GAN-D] it=... |g|=1.5313e-01 有梯度=32/32 maxdW=6.5267e-05 lr=5.00e-05
```

| 指标 | 健康 | 异常含义 |
|---|---|---|
| `std` | ≈ 1.0 | ≈ 0.02 → 被兜底洗过 |
| `|w|` | ≈ 3113（dims=16） | 60~90 → 同上 |
| `gain = dz/dinmax` | > 0.01 | ≈ 1e-9 或 0 → 输出与输入无关 |
| `dz` | 1e-3 量级 | 精确 0 → 判别器是常数函数 |
| `\|g\|` | > 0 | = 0 → 计算图断了 |
| `有梯度` | 32/32 | 0/32 → 同上去查 `d1f`/`tgt_d1` 的建图时机 |
| `maxdW` | ≈ lr | = 0 且 `\|g\|>0` → 优化器没动（lr=0 / step 被跳过） |

`dz` 用 `%.3e` 而不是 `%.5f`：后者只分辨到 5e-6，`1e-11` 和 `0` 打印出来一样，
会把「正在变坏」和「完全死透」混为一谈。

---

## 7. 遗留（未验证）

- **`gan_power = 0.01`**：iperov 的典型值是 **0.1**，我们是它的十分之一。
  修复后 `gap` 已经在 0 附近波动（`+0.0136 / +0.0035 / +0.0163`）、`dz` 从
  `0.00000` 涨到 `1.5e-03`、`gain` 从 `9.4e-3` 到 `4.5e-2` —— **机制通了但信号弱**。
  原因很具体：`有效差分信号 = din × gain ≈ 0.003 × 0.045 ≈ 1.4e-4`，而正常 GAN 是
  `0.5 × 0.5 = 0.25`，差 1800 倍。`din` 小是因为 `pred ≈ target`（`src_loss` 才 0.077）。
  **把 `gan_power` 提上去，G 被迫偏离、产生可抓的差异**，是最后一个没试的变量。

- **`d_gan` 的目标值**：改用 LSGAN（`(z_t−1)² + z_p²`）能让梯度在 `z=0` 处
  不再对称抵消（`∂/∂z_t = −2`、`∂/∂z_p = 0`）。代价是 `d_gan` 数值意义变了，
  不再是 `2·ln2` 这个对数判据。未实施。

---

## 8. 复现与验证

```powershell
# 看当前 D 的实际尺度（健康 ≈3113，坏 ≈62）
Select-String -Path 'workspace\.cache\_train_last.log' -Pattern 'D_src 构建' | Select-Object -Last 1
```

```powershell
# 直接检查存档里的 kernel std（0.0200 = 被洗过）
& '.\runtime\unified\python.exe' -c @"
import zipfile, io, numpy as np
z = zipfile.ZipFile(r'workspace\model\DF-UDT416_SAEHD_GAN.pth')
names = sorted([n for n in z.namelist() if n.endswith('.npy')], key=lambda s: int(s.split('_')[1].split('.')[0]))
for i in (0, 1, 2):
    a = np.load(io.BytesIO(z.read(names[i])))
    print('%s shape=%s std=%.4f' % (names[i], a.shape, a.std()))
"@
```
