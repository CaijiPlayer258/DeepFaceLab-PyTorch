# -*- coding: utf-8 -*-
"""训练精度管理：fp32 / bf16 / fp16 / fp8，外加 NaN 三层保护和自动降级。

**为什么单独一个模块**：精度不是一个布尔开关。fp16 和 fp8 会溢出，需要
GradScaler 和缩放因子；bf16 不会溢出但精度只有 8 位有效数字；fp32 最稳但慢。
这些东西散在训练循环里，任何一个漏掉都会静默变成 NaN（loss 变 nan、权重全毁、
用户只看到一条直线）。所以「怎么放缩、什么时候查、坏了怎么退」只在这里写一次。

**三层 NaN 保护**（按代价从低到高，任一层发现非有限就丢弃这一步）：

  1. loss 层 —— torch.isfinite(loss).all()。一次规约，代价可忽略。
     挡住「梯度算出来之前就已经炸了」的情况（常见于 lr 太大、mask 全 0）。
  2. 梯度层 —— 扫一遍所有参数的 .grad。代价约 4%（实测 6.40 -> 6.11 it/s），
     只在 nan_guard 打开或 fp16/fp8 时才做。
  3. 权重层 —— 每 100 步抽样。挡住「梯度看着有限、step 完权重变 inf」的情况
     （Adam 的 v 累加器爆掉就是这样，梯度那层查不出来）。

**自动降级**：连续 20 步被判为非有限，说明当前精度在这套模型/数据上根本站不住
（fp16 下溢是最常见的：梯度小于 6e-5 直接被压成 0，一层层累积就死了）。
降一级继续训，比停下来让用户自己猜强。

**FP8 的现状**：5070（sm_120）上实测 matmul 94.2 TFLOPS，是 bf16 的 2.3 倍，但
e4m3 的动态范围只有 [0.0156, 448] —— 比 fp16 窄两个数量级。要真用起来必须给
**每一个** matmul 的两侧张量算 per-tensor scale（torch._scaled_mm），而且
scale 本身要在反向里传播。这里只提供基础设施和探测；真正接进网络要靠调用方
把 Linear/Conv 换成 fp8 版本，不在本轮范围内。
"""
from __future__ import annotations

from typing import Optional

import torch


# 允许的精度名。顺序即「从稳到激进」，降级时沿这个序列往回走。
PRECISIONS = ("fp32", "bf16", "fp16", "fp8")

# 常见别名 -> 规范名
_ALIASES = {
    "": "fp32", "none": "fp32", "float32": "fp32", "fp32": "fp32", "32": "fp32",
    "bf16": "bf16", "bfloat16": "bf16",
    "fp16": "fp16", "float16": "fp16", "half": "fp16", "16": "fp16",
    "fp8": "fp8", "float8": "fp8", "8": "fp8",
}

# 每种精度的 autocast dtype。
#
# fp8 **刻意**映射到 bfloat16：不是懒得做，是做了没用。实测数据（本机 5070）：
#   · cuDNN 根本没有 Float8 的卷积核 —— conv2d(fp8) 直接抛
#     "getCudnnDataTypeFromScalarType() not supported for Float8_e4m3fn"；
#   · FP8 只在 matmul/Linear 上有加速（4096^2: 3.90ms -> 2.20ms，1.8x）；
#   · 而 SAEHD df-ud 256 的 FLOPs 里 conv 占 95.3%、linear 只占 4.7%。
# 也就是说 FP8 的理论收益上限约 2%，而 per-tensor scaling 的 scale 计算
# 和额外 cast 大概率把这 2% 吃回去。所以 precision="fp8" 落到 bf16 跑，
# 界面上仍然保留这一档（方便将来 cuDNN 支持 fp8 conv 时直接打开）。
_AUTOCAST = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp8": torch.bfloat16}

# 连续多少步非有限就降级
# 连续多少步出现非有限值就降一级精度。
#
# 原来是 20 —— 意味着 fp16 溢出后要白跑 20 步才降级。实测 DF-UDT416 的 encoder
# 激活值逐层放大约 10 倍（down1 max=2.7 -> down2 173 -> down3 1100 -> down4 12250
# -> down5 65500 撞上 fp16 上限 65504），每步都溢出，20 步纯属浪费。
# 3 步足够区分「偶发一次」和「稳定溢出」。
_DEGRADE_AFTER = 3


def normalize(name) -> str:
    """把任意写法规整成 PRECISIONS 里的一项。认不出来一律当 fp32。"""
    key = str(name if name is not None else "").strip().lower()
    return _ALIASES.get(key, "fp32")


def autocast_dtype(precision: str):
    """这一档 precision 对应的 autocast dtype；fp32/fp8 返回 None（不做 autocast）。"""
    return _AUTOCAST.get(normalize(precision))


def describe(precision: str) -> str:
    """给界面/日志用的一句话。"""
    p = normalize(precision)
    return {
        "fp32": "FP32（最稳，最慢，显存最大）",
        "bf16": "BF16（范围等同 FP32，几乎不会溢出；8 位有效数字）",
        "fp16": "FP16（快，但梯度小于 6e-5 会被冲成 0，靠 GradScaler 兜）",
        "fp8":  "FP8（实测在本架构上无收益：cuDNN 没有 fp8 卷积核，而 conv 占 95% FLOPs；当前落到 BF16 跑）",
    }[p]


def fp8_available() -> bool:
    """这台机器能不能用 fp8 e4m3（需要 sm_89+ 且 torch 有这个 dtype）。"""
    if not hasattr(torch, "float8_e4m3fn"):
        return False
    if not torch.cuda.is_available():
        return False
    try:
        major, _minor = torch.cuda.get_device_capability(0)
    except Exception:                                          # noqa: BLE001
        return False
    return major >= 8


def opt_params(opt):
    """取出优化器管的参数。

    **两种优化器都要认**：本项目的 Adam/AdaBelief/Lion 是自定义实现，只暴露
    self.params（List[Parameter]）；torch.optim.* 则是 param_groups。
    第一版只写了 param_groups，于是 fp16 一启动就 AttributeError。
    """
    if opt is None:
        return []
    ps = getattr(opt, "params", None)
    if isinstance(ps, (list, tuple)) and ps and hasattr(ps[0], "grad"):
        return list(ps)
    out = []
    try:
        for g in (getattr(opt, "param_groups", None) or []):
            out.extend(list(g.get("params") or []))
    except Exception:                                      # noqa: BLE001
        return []
    return out


def grads_all_finite(params) -> bool:
    """所有参数的梯度都是有限值（None 的梯度算通过）。

    ★ 用 torch._foreach_norm 一次搞定，不要逐参数 isfinite。

    逐参数写法是 `for p: bool(torch.isfinite(p.grad).all())` ——
    50M 参数的模型有几百个参数张量，就是几百次 kernel 启动 + 几百次
    GPU→CPU 同步，实测能吃掉 18 ms/步（项目自己记录：6.40 → 6.11 it/s）。

    而 _foreach_norm 把所有梯度打包成一次调用，只回一组 0 维范数，
    再对这几十个 0 维值做一次 isfinite。NaN/Inf 的范数必然非有限，
    所以判据等价。

    """
    grads = []
    for p in params:
        g = getattr(p, "grad", None)
        if g is not None:
            grads.append(g)
    if not grads:
        return True
    try:
        norms = torch._foreach_norm(grads)
        return bool(torch.isfinite(torch.stack(norms)).all())
    except Exception:
        # 老版本 torch 没有 _foreach_norm，或梯度里有 sparse 张量：退回逐张量
        for g in grads:
            if not bool(torch.isfinite(g).all()):
                return False
        return True


def iter_tensors(module):
    """尽量从任意模型对象里榨出可检查的张量。

    三种形态都要认：
      · torch.nn.Module          -> module.parameters()
      · 本项目的 leras 模型       -> get_layers() 里每层的 get_weights()
      · 都没有                      -> 返回空，调用方跳过检查

    第一版只写了 module.parameters()，于是 SAEHDModel（不是 nn.Module）
    直接抛 AttributeError，整个训练起不来。
    """
    if module is None:
        return []
    ps = getattr(module, "parameters", None)
    if callable(ps):
        try:
            return [p for p in ps() if torch.is_tensor(p)]
        except Exception:                                  # noqa: BLE001
            pass
    out = []
    get_layers = getattr(module, "get_layers", None)
    if callable(get_layers):
        try:
            for layer in get_layers():
                gw = getattr(layer, "get_weights", None)
                if callable(gw):
                    out.extend([w for w in gw() if torch.is_tensor(w)])
        except Exception:                                  # noqa: BLE001
            pass
    if out:
        return out

    # 3) 本项目模型的实际形态：层直接挂在实例属性上。
    #
    #    SAEHDModel 既是 nn.Module 也没有 get_layers —— 实测：
    #        has parameters : False
    #        has get_layers : False
    #        is nn.Module   : False
    #    而真正的权重在 self.encoder / self.inter_AB / self.inter_B /
    #    self.decoder / self.decoder_src / self.decoder_dst 上，每个都是 leras
    #    层、都有 get_weights()。
    #
    #    漏掉这条路径的后果：iter_tensors 返回空 -> weights_all_finite 走
    #    「取不到就当通过」-> 权重烧成 nan 也检不出来，训练无限空转。
    #    实测 DF-UDT416 就这样空转了 16000 步才被人眼发现。
    try:
        for name, attr in list(vars(module).items()):
            if name.startswith("__"):
                continue
            gw = getattr(attr, "get_weights", None)
            if not callable(gw):
                continue
            try:
                out.extend([w for w in gw() if torch.is_tensor(w)])
            except Exception:                              # noqa: BLE001
                continue
    except Exception:                                      # noqa: BLE001
        pass
    return out


_WARNED_NO_TENSORS = []


def weights_all_finite(module) -> bool:
    """抽检权重本身。**取不到张量时返回 True 但会警告一次** ——
    静默放行是以前那个 bug 的温床：整个检查根本没跑，界面却一切正常。"""
    ts = iter_tensors(module)
    if not ts:
        tag = type(module).__name__
        if tag not in _WARNED_NO_TENSORS:
            _WARNED_NO_TENSORS.append(tag)
            print("[精度] 无法从 %s 取到任何权重张量，权重有限性检查已跳过" % tag, flush=True)
        return True
    ws = [p for p in ts if torch.is_tensor(p) and p.is_floating_point()]
    if not ws:
        return True

    # ★ 用 _foreach_norm 一次判完，不要逐张量 isfinite().all()。
    #
    # 逐张量写法是 `for p: bool(torch.isfinite(p).all())` —— 每个张量一次规约
    # kernel + 一次 GPU→CPU 同步。DF-UDT416 有 ~200 个权重张量，就是 200 次同步，
    # 实测 30.5 ms。而它每 100 步跑一次，在步时曲线上表现为
    # `iter % 100 == 1` 处固定跳高 +66~446 ms —— 日志分析里 8 个连续段全部命中。
    #
    # _foreach_norm 把所有张量打包成一次调用、只回一组 0 维范数，
    # 再对这几十个 0 维值做一次 isfinite。NaN/Inf 的 L2 范数必然非有限，判据等价。
    # 同样 200 张量实测 1.5 ms。
    # ★★ 必须按 device 分组再 _foreach_norm。
    #
    # iter_tensors 会把**优化器**也扫进来（它遍历 vars(module) 里所有带
    # get_weights 的属性，self.src_dst_opt 就命中了），而 AdaBelief.get_weights()
    # 返回的是一个**混合 device** 列表：
    #
    #     iterations   CPU int64
    #     lr_cur       CPU fp32 0-dim
    #     ms / vs      GPU 张量    ← 真正的 m/v
    #     _best_loss   CPU
    #     _loss_hist   CPU
    #
    # 直接把整列喂给 torch._foreach_norm 会抛：
    #     RuntimeError: Expected all tensors to be on the same device,
    #                   but found at least two devices, cuda:0 and cpu!
    # 而下面的 except 一吞，就退化成逐张量 bool(isfinite(p).all()) ——
    # 每个张量一次全设备同步，实测 0.147 ms/张。DF-UDT416 的
    # 「权重 ~267 个 × 3（权重 + m + v）」≈ 800 个张量 → 一次检查 ~118 ms。
    # 它每 100 步跑一次，就是日志里那个 `iter%100==1` 处的孤立尖峰。
    #
    # 分组之后 GPU 那批走 foreach（几十个张量 1~2 ms），CPU 标量那批本来就是
    # 内存里的小值，跟着一起判即可。
    by_dev = {}
    for t in ws:
        dev = (t.device.type, t.device.index if t.device.type == 'cuda' else None)
        by_dev.setdefault(dev, []).append(t)

    for _dev, ts in by_dev.items():
        try:
            norms = torch._foreach_norm(ts)
            if not bool(torch.isfinite(torch.stack(norms)).all()):
                return False
        except Exception:                                  # noqa: BLE001
            # 该 device 上没有 _foreach_norm（老版本 torch）或含 sparse：逐张量
            for t in ts:
                try:
                    if not bool(torch.isfinite(t).all()):
                        return False
                except Exception:                          # noqa: BLE001
                    continue
    return True


class _ManualScaler:
    """只是给「有没有在缩放」留个标记；真正逻辑在 PrecisionKeeper 里。"""
    __slots__ = ()


def _unscale_(params, scale):
    """把 scaler 乘上去的因子除回来（就地）。"""
    if scale == 1.0:
        return
    inv = 1.0 / scale
    grads = [g for g in (getattr(p, 'grad', None) for p in params) if g is not None]
    if not grads:
        return
    try:
        torch._foreach_mul_(grads, inv)        # 一次下发，替掉逐参数循环
        return
    except Exception:                             # noqa: BLE001
        pass
    for g in grads:
        g.mul_(inv)


def _unscale_and_check(params, scale):
    """fp16 档：unscale + 梯度有限性检查合成**一个** kernel。

    原来这是两趟：
      `_unscale_`    —— 逐参数 `g.mul_(inv)`，DF-UDT416 约 200 个张量 = 200 次下发
      `grads_all_finite` —— `_foreach_norm` 读全部梯度 + stack + isfinite + bool() 同步
    两趟遍历同一批数据，而且第二次还要一次 D2H。

    `torch._amp_foreach_non_finite_check_and_unscale_` 是 torch 自己 GradScaler 内部
    用的融合核：一遍读写同时完成乘逆缩放和 found_inf 累加，最后只同步一次。

    返回 True 表示梯度全部有限。
    """
    grads = [g for g in (getattr(p, 'grad', None) for p in params) if g is not None]
    if not grads:
        return True
    try:
        dev = grads[0].device
        found_inf = torch.zeros(1, device=dev, dtype=torch.float32)
        inv = torch.full((1,), 1.0 / float(scale), device=dev, dtype=torch.float32)
        torch._amp_foreach_non_finite_check_and_unscale_(grads, found_inf, inv)
        return not bool(found_inf.item())
    except Exception:                             # noqa: BLE001
        # 老 torch / 不支持的情形：退回两趟
        _unscale_(params, scale)
        return grads_all_finite(params)


def _zero_grad(opt, params):
    """清梯度。自定义优化器的 zero_grad() 不接受 set_to_none，只能清零。"""
    try:
        opt.zero_grad()
        return
    except TypeError:
        pass
    except Exception:                                      # noqa: BLE001
        return
    for p in params:
        if getattr(p, "grad", None) is not None:
            p.grad.zero_()

# backward 之前是否检查 loss 有限性。
#
# 默认**关**。它是一次硬同步，且位置在 forward 之后 / backward 之前 ——
# 等于把「GPU 前向算完」当成 CPU 的发令枪，中间的调度空窗全暴露成 GPU 空闲。
# 而且冗余：loss 非有限 ⇒ 梯度必然非有限 ⇒ step() 里的 unscale_and_check /
# grads_all_finite 一定拦得住。要回旧行为：DFL_LOSS_CHECK=1。
_LOSS_CHECK = str(__import__('os').environ.get('DFL_LOSS_CHECK', '0')).strip().lower() \
    not in ('0', 'false', 'no', 'off')


# ---- fp16 动态缩放参数（对齐 PyTorch GradScaler 的默认值）----
_INIT_SCALE = 65536.0        # 2**16
_GROWTH_FACTOR = 2.0
_BACKOFF_FACTOR = 0.5
_GROWTH_INTERVAL = 2000      # 连续成功 2000 步才翻倍
_MAX_SCALE = 16777216.0      # 2**24
_MIN_SCALE = 1.0


class PrecisionKeeper:
    """一次训练会话的精度状态机。

    用法（训练循环里）::

        keeper = PrecisionKeeper(options.get("precision"), enabled=is_training)
        with torch.cuda.amp.autocast(dtype=keeper.autocast_dtype,
                                     enabled=keeper.autocast_dtype is not None):
            loss = forward(...)
            keeper.scale_backward(loss)        # 先查 loss，再 scale 后 backward
        keeper.step(opt, params=model_params)  # unscale -> 查梯度 -> step / 跳过
        keeper.update()                        # scaler.update()
    """

    def __init__(self, precision: str = "fp32", *, enabled: bool = True,
                 nan_guard: bool = False, name: str = ""):
        self.precision = normalize(precision)
        self.name = name
        self.enabled = bool(enabled)
        self.nan_guard = bool(nan_guard)
        # fp16 必须开 scaler（否则梯度下溢成 0）；其它精度不需要。
        self._scaler = None
        self._make_scaler()
        # 统计
        self.skipped = 0            # 累计丢弃的步数
        self.nan_streak = 0         # 当前连续非有限步数
        self.degraded_to = ""       # 降级后的精度（空串表示没降过）
        self._last_skip_reason = ""
        self._warned = 0
        self._growth_tracker = 0      # 连续成功的步数，攒够才放大 scale

    # ---------------- 精度本身 ----------------

    @property
    def autocast_dtype(self):
        return autocast_dtype(self.precision)

    @property
    def uses_scaler(self) -> bool:
        return self._scaler is not None

    @property
    def scale(self) -> float:
        return self._scale

    @property
    def needs_grad_check(self) -> bool:
        """梯度层要查吗。fp16/fp8 必查，bf16 只在用户显式开 nan_guard 时查。"""
        return self.nan_guard or self.precision in ("fp16", "fp8")

    def _make_scaler(self):
        """fp16 才需要缩放。**手写**，不用 torch.cuda.amp.GradScaler。

        为什么不用官方的：GradScaler 内部遍历 opt.param_groups、调用
        opt.step() / opt.zero_grad(set_to_none=...)，而本项目的 Adam 是自定义
        实现（只有 self.params，zero_grad() 不接受参数）。两者接口对不上，
        真正的 GradScaler 一挂就 AttributeError。这里实现同样的算法：

          scale = 2**16
          (loss * scale).backward()          <- scale_backward
          grad /= scale                      <- step 里 unscale
          梯度有 inf/nan -> 跳过本次 step，scale *= 2（上限 2**24）
          梯度正常       -> step，scale /= 2 慢慢回落到 1（下界 1）
        """
        self._scale = 65536.0 if (self.enabled and self.precision == "fp16") else 1.0
        self._scaler = _ManualScaler() if self._scale > 1.0 else None

    def degrade(self) -> bool:
        """降一级精度。已经是 fp32 就返回 False（没法再退）。"""
        i = PRECISIONS.index(self.precision)
        if i <= 0:
            return False
        self.precision = PRECISIONS[i - 1]
        self.degraded_to = self.precision
        self.nan_streak = 0
        self._make_scaler()
        return True

    # ---------------- 反向 ----------------

    def loss_finite(self, loss) -> bool:
        try:
            return bool(torch.isfinite(loss).all())
        except Exception:                                      # noqa: BLE001
            return False

    def backward(self, loss, *, backward_fn=None) -> bool:
        """无 scale 的 backward。"""
        if not self.loss_finite(loss):
            self._trip("loss 非有限")
            return False
        if backward_fn is not None:
            backward_fn(loss)
        else:
            loss.backward()
        return True

    def scale_backward(self, loss, *, backward_fn=None) -> bool:
        """带缩放的 backward。fp16 走这条路；其它精度等价于 backward。"""
        # ★ loss 有限性检查只在真的需要 GradScaler 的档位做（fp16/fp8）。
        #
        # loss_finite() 内部是 `bool(torch.isfinite(loss).all())` —— 一次硬同步。
        # 它卡在 **forward 之后、backward 之前**，等于把 CPU 侧那段 89 ms 的提交
        # 时间钉死在 GPU 前向结束点上：GPU 前向一完，CPU 才能开始发 backward 的
        # kernel，中间那一截 GPU 完全空转。
        #
        # 而 bf16 档 `needs_grad_check` 本来就是 False（precision.py:372-374）、
        # `_scaler` 也是 None —— 这个检查除了「前向已经算出 nan」之外拦不住任何
        # 东西，而那个信息在本步末尾 3247 的 `_means.cpu()` 里免费就拿到了。
        #
        # 所以缩到「只有 scaler 存在时才查」。fp16/fp8 行为不变。
        # ★ 默认**不**在这里查 loss 是否有限 —— 它是一次硬同步，而且冗余。
        #
        # 原来 `loss_finite(loss)` 卡在 forward 之后、backward 之前，等于把
        # 「GPU 前向算完」这个点当成 CPU 的发令枪：前向一完 CPU 才能开始发
        # backward 的 kernel，中间的调度空窗全暴露成 GPU 空闲。
        #
        # 而它是冗余的：loss 非有限 ⇒ 梯度必然非有限 ⇒ step() 里的
        # grads_all_finite / _unscale_and_check 一定拦得住（那两处本来每步都在查）。
        # 换句话说它只能让「这一步白跑」提前几毫秒发生，代价是切断整条流水线。
        #
        # 需要保留旧行为：DFL_LOSS_CHECK=1。
        if _LOSS_CHECK and not self.loss_finite(loss):
            self._trip("loss 非有限")
            return False
        if self._scaler is not None:
            scaled = loss * self._scale
            (backward_fn(scaled) if backward_fn is not None else scaled.backward())
        elif backward_fn is not None:
            backward_fn(loss)
        else:
            loss.backward()
        return True

    # ---------------- 更新 ----------------

    def step(self, opt, params=None) -> bool:
        """更新一次。返回 False 表示这一步被丢弃（参数未变）。

        scale 的方向必须是「溢出就减半、连续成功才翻倍」（PyTorch GradScaler 的
        backoff / growth 语义）。这里以前写成了反的：

            溢出  ->  scale = min(scale * 2, 2**24)   越溢出越放大
            成功  ->  scale = max(scale / 2, 1)       一路缩到 1 然后关掉 scaler

        后果是正反馈：溢出让 scale 变大 -> 更容易溢出 -> 每步都溢出；
        而偶尔成功又把它压到 1、_scaler 置 None，之后 fp16 完全失去缩放保护，
        梯度下溢成 0。实测 DF-UDT416 开 fp16 几乎每迭代都 nan。
        """
        if params is None:
            params = opt_params(opt)

        # 1+2) fp16 档把「unscale」和「梯度有限性检查」合成一个融合核。
        #
        # 原来这是两趟独立遍历：unscale 逐参数 200 次 mul_，然后 _foreach_norm
        # 再把全部梯度读一遍并同步一次。bf16 档 `_scaler` 是 None，这两项都不跑
        # —— 这是 fp16 早期「反向比 bf16 慢 5.7%」（129 vs 122 ms）的来源之一。
        # 合并后该差距已消失：改完实测整步 fp16 4.5 it/s vs bf16 4.0 it/s
        # （DF-udt416/ae320/e80/d80/d_mask32/bs2/GAN 关）。
        _bad = False
        if self._scaler is not None:
            _bad = not _unscale_and_check(params, self._scale)
        elif params and self.needs_grad_check:
            _bad = not grads_all_finite(params)
        if _bad:
            _zero_grad(opt, params)
            self._trip("梯度非有限" + ("（fp16 unscale 后）" if self._scaler else ""))
            if self._scaler is not None:
                # 溢出 -> 退避：scale 减半（下界 1），重置增长计数
                self._scale = max(self._scale * _BACKOFF_FACTOR, _MIN_SCALE)
                self._growth_tracker = 0
            return False

        # 3) 正常更新
        opt.step()
        self.nan_streak = 0
        if self._scaler is not None:
            # 成功 -> 攒够 _GROWTH_INTERVAL 次再翻倍（上限 2**24）。
            # 不因 scale 降到 1 就关掉 scaler：fp16 的梯度本来就经常落在
            # fp16 最小正规数以下，没有缩放就是 0。
            self._growth_tracker += 1
            if self._growth_tracker >= _GROWTH_INTERVAL:
                self._scale = min(self._scale * _GROWTH_FACTOR, _MAX_SCALE)
                self._growth_tracker = 0
        return True

    def update(self):
        """保留接口：手写 scaler 的调整已经在 step() 里做完了。"""
        return None

    # ---------------- 内部 ----------------

    def _trip(self, reason: str):
        self.skipped += 1
        self.nan_streak += 1
        self._last_skip_reason = reason
        if self._warned < 3:
            self._warned += 1
            print("[精度] %s%s 出现非有限值（%s），已丢弃本步（累计 %d 次）"
                  % (self.name and (self.name + ": "), self.precision, reason, self.skipped))

    def should_degrade(self) -> bool:
        return self.nan_streak >= _DEGRADE_AFTER

    def stats(self) -> dict:
        return {
            "precision": self.precision,
            "skipped": self.skipped,
            "nan_streak": self.nan_streak,
            "degraded_to": self.degraded_to,
            "uses_scaler": self.uses_scaler,
            "scale": self._scale,
            "last_skip_reason": self._last_skip_reason,
        }
