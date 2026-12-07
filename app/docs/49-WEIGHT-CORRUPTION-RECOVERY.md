# 49 · DF-UDT416 权重损坏后的恢复步骤

## 发生了什么

`_opt_params` 只认 `torch.optim.*` 的 `param_groups`，而本项目的 Adam 是自定义实现、
只有 `self.params`。异常被 `except` 吞成空列表后，三道保护同时失效：

```
_unscale_([], scale)     什么都不做    -> 梯度保持 65536 倍（fp16）
grads_all_finite([])     返回 True     -> 溢出检查完全跳过
opt.step()               用放大 65536 倍的梯度更新 -> 权重爆成 inf/nan
```

fp32 时 `_scale = 1.0` 看不出问题，切到 fp16 必炸。已在提交 `4e6c09b` 修复。

`DF-UDT416` 的损伤：从 `iter 4,016,852` 起，连续 16,001 步 loss 全是 nan。

## 现有资产盘点（本机实测）

| 位置 | 内容 | 状态 |
|---|---|---|
| `DF-UDT416_SAEHD_data.dat` | iter 4,032,852 | **16,001 条 nan**，报废 |
| `DF-UDT416_SAEHD_data.dat.bak` | iter 4,016,852 | **0 nan**，最后 3 条 [0.438,0.882] [0.302,1.010] [0.471,0.833] |
| `DF-UDT416_SAEHD_*.pth` | 当前权重 | 可能是 nan 权重（训练在写，未验） |
| `DF-UDT416_SAEHD_autobackups/01..24` | iter 4,021,352 ~ 4,032,852 | **24 份全是 nan**，全部报废 |
| `old/DF-UDT416_SAEHD_data.dat` | iter 4,016,852 | **0 nan**（11-24）|
| `old/DF-UDT416_SAEHD_*.npy` | TF 格式权重（11-29）| **全部干净**：encoder 18 张量 max\|w\|4.949 / inter 4 张量 0.6005 / dec_src 44 张量 1.300 / dec_dst 44 张量 1.501 |

**关键结论：`old/` 里那套是 11-29 的完整、干净备份，iter 4,016,852，正好是崩溃前。**

## 恢复步骤（已验证）

### 0. 先停训练

确认 `DF-UDT416` 的训练进程已退出（否则 `.train.lock` 会挡住）。

### 1. 把报废文件挪走（不要删）

```powershell
cd D:\MyProject\DeepFaceLab-PyTorch-4.1\workspace\model
New-Item -ItemType Directory -Force _corrupt | Out-Null
Move-Item DF-UDT416_SAEHD_*.pth          _corrupt\
Move-Item DF-UDT416_SAEHD_*.names.json   _corrupt\
Move-Item DF-UDT416_SAEHD_data.dat       _corrupt\
Move-Item DF-UDT416_SAEHD_autobackups    _corrupt\ -ErrorAction SilentlyContinue
```

### 2. 从 old/ 取回干净的那一套

```powershell
Copy-Item old\DF-UDT416_SAEHD_*.npy  .\
Copy-Item old\DF-UDT416_SAEHD_data.dat .\
```

### 3. TF(.npy) -> torch(.pth)

```powershell
cd D:\MyProject\DeepFaceLab-PyTorch-4.1
.\.\runtime\unified\python.exe app\tools\migrate\convert_tf_to_torch.py `
    --model SAEHD --model-dir workspace\model --name DF-UDT416_SAEHD
```

预期输出（本机实测）：

```
[convert] DF-UDT416 (SAEHD): .npy -> .pth
├ encoder: .npy → .pth
├ inter: .npy → .pth
├ decoder_src: .npy → .pth
└ decoder_dst: .npy → .pth
  9 old .npy files archived to old/
[OK] DF-UDT416 转换完成
```

（退出码可能是 1 —— PowerShell 把 stderr 里的 tqdm 进度条当错误。看 `[OK]` 那行就行。）

### 4. 验证转换结果

`.pth` 是 zip 格式（里面是 `param_N.npy`），`torch.load` 打不开，要用 zipfile 读：

```python
import zipfile, io, numpy as np
with zipfile.ZipFile("DF-UDT416_SAEHD_encoder.pth") as zf:
    for n in [x for x in zf.namelist() if x.endswith(".npy")]:
        arr = np.load(io.BytesIO(zf.read(n)), allow_pickle=False)
        assert np.isfinite(arr).all(), n
```

本机实测转换结果（与源 `.npy` 数值一致）：

```
decoder_dst.pth   44 个张量, 非有限 0, max|w| 1.5012
decoder_src.pth   44 个张量, 非有限 0, max|w| 1.2999
encoder.pth       18 个张量, 非有限 0, max|w| 4.9490
inter.pth          4 个张量, 非有限 0, max|w| 0.6005
```

### 5. 重启训练

这次引擎已经修过 `_opt_params`，fp16 的 unscale 和梯度检查会正常工作。
开训后前几十步应当看到正常的 loss（3~5 区间），不应出现 nan。

## 为什么 autobackups 全都救不了

`DF-UDT416_SAEHD_autobackups/01..24` 的时间戳全是 `12-07 08:08`，iter 从
4,032,852 递减到 4,021,352 —— **全都在崩溃点（4,016,852）之后**，所以每份的
最后 2000 条 loss 都是 nan。轮转备份间隔 500 步，而崩溃已经持续了 16000 步，
把 24 个槽位全冲掉了。

这也是为什么「权重坏了必须停训练」这条修改（同一提交）很重要：
再晚一点，连 `old/` 之外的任何退路都会没有。

## 后续建议

1. **开训前先备份**一整份 `DF-UDT416_SAEHD_*`（尤其是切精度、改累积这类改动之前）
2. 训练页留意 loss 曲线：一旦出现 nan 立刻停，不要再让它跑
3. 本次修复后会抛 `RuntimeError: 权重已损坏`，不会再有「静默空转」
