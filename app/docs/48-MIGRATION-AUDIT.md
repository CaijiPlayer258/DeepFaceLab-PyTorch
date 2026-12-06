# 48 · 4.0 → 4.1 迁移遗漏审计

起因：`accum_steps` 这个键 4.1 界面能填、能写进 dat，但引擎侧一行实现都没有。
它是 4.0 里有的功能，迁移时漏了。这份文档记录一次系统排查：**还有没有别的同类遗漏**。

## 基准

```
D:\MyProject\DeepFaceLab-PyTorch        我们的 4.0（core/ + models/ 结构）
D:\MyProject\DeepFaceLab-PyTorch-4.1    当前项目（4.1，app/engine 结构）
D:\MyProject\iperov-dfl                 DFL 官方 2.0，**不是** 4.0，不能当参考
```

## 排查结果

| 维度 | 方法 | 结果 |
|---|---|---|
| options 键 | 提取两边所有 `load_or_def_option` / `options[...]=` 的键求差集 | **4.0 独有仅 `use_fp16`**（4.1 用 `precision` 字符串替代）。`accum_steps` 两边都有，所以键对比抓不到「有键没实现」 |
| 方法名 | AST 提取 `ModelBase` / `Model_SAEHD` / `Trainer` 的方法集合求差 | `Model_SAEHD`、`Trainer` **4.0 的方法 4.1 全有**；`ModelBase` 只差 `_rjust`（终端右对齐辅助） |
| 方法体 | 逐方法比对字符串常量 + 调用名的特征集合 | 只有 `get_summary_text` 差异大（4.1 重写过摘要文案），其余一致 |
| `train_one_step` | AST 节点数 + 特征差 | 4.0 1531 节点 / 4.1 1780 节点。4.0 独有特征只有 `backward`（4.1 走 `_prec.scale_backward`）和 `stack`（4.1 换成分行 `detach().cpu()`） |
| 顶层目录 | 目录名求差 | 4.0 独有：`qtex/`、`PyQt-SiliconUI-main/`、`ui/`（Qt 界面）、`DataAugmenter/`、`MaskProcessor/`、`biliauth/`、`python/`、`hypothesis/`、`_align_gate/`、`assets/` — **全是 4.1 已用别的形式取代的** |
| 共有目录的文件 | 逐目录求差 | `core/biliauth/*` → 4.1 有 `backend_bili`；`mainscripts/ExportDFM.py` → 4.1 用 `backend_models` 导出；`models/Model_*/Model.py`（5 个）→ TF 时代遗留，4.1 用 `Model_pytorch.py` |
| `core/leras` | 文件名 + 方法名 | 4.0 独有只有 `archis/archi_spec.py`（20 行转发层，真实现是 `core/archi_names.py`，4.1 有这个文件） |
| optimizers | 方法名求差 | 4.0 的 `_global_norm` → 4.1 的 `optimizers/_chunked.py`（分块累加，更省显存）；`_res_of` → 4.1 的 `_eps_of`。**都不是缺失** |

## 唯一的真遗漏

**`accum_steps`（梯度累积）** —— 已在提交 `135131b` 修好。

4.0 的实现在 `models/Model_SAEHD/Model_pytorch.py:2064-2113`，用 `_accum_i` 窗口计数：

```python
_acc = max(1, int(self.options.get("accum_steps", ...) or 1))
_ai  = int(getattr(self, "_accum_i", 0))
_do_step = (_ai + 1) >= _acc      # 窗口末步才 step
_first   = _ai == 0               # 窗口首步才 zero_grad

if _acc > 1:  G_loss = G_loss / _acc
if _first:    opt.zero_grad()
.backward()
if _do_step:  opt.step()
self._accum_i = 0 if _do_step else (_ai + 1)
```

## 为什么键对比抓不到这类问题

`accum_steps` 在 4.1 里是存在的：

```
app/engine/models/ModelBase.py:1525   accum_steps : 累积次数      <- 标签映射
app/engine/models/ModelBase.py:1577   accum_steps : 训练设置      <- 分组映射
```

所以它「有引用」。真正的漏洞是**只有标签、没有消费代码**。

为此补了一次专门检查（排除纯标签行之后的真实引用数）：

- 只声明 + 只有标签、零真实使用的键：**0 个**
- 真实引用 <= 2 次的键：`freeze_decoderB`（DeepFakeLarge，有 if 分支）、`loader_skip` / `use_eca`（XSegLite，传给模型构造）—— 三个都在正常使用

## 结论

到目前为止，**`accum_steps` 是唯一一处「4.0 有、4.1 漏」的功能**。
其余差异要么是 4.1 主动重新实现（`precision` 取代 `use_fp16`、`_chunked` 取代 `_global_norm`），
要么是 4.1 已经不再需要的（Qt UI、TF 模型文件）。

## 检查方法可复用

以后要再查同类问题，四步：

1. **键差集** —— `load_or_def_option` 提取，抓「4.0 有、4.1 完全没有」
2. **标签过滤** —— 排除纯标签行后的真实引用数，抓「有键没实现」
3. **方法差集** —— AST 提取类方法名，抓「整个方法没搬」
4. **方法体特征差** —— 字符串常量 + 调用名集合，抓「方法在但少了一段逻辑」
