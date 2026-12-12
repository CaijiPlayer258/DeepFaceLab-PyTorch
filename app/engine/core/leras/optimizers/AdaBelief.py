import math
from typing import Iterable, List, Optional

import numpy as np
import torch
from . import _chunked as _ch

from core.leras import nn

# ── 关于 vars_on_cpu / lr_dropout_on_cpu：故意不实现，已知且不打算修 ──────────
# 这两个形参是 TF 版留下的接口：TF 里可以把优化器状态放 CPU 内存，省显存。
# 移植到 PyTorch 之后签名保留了下来（不破坏调用方），但函数体里根本不读它们 ——
# 状态一律 torch.zeros_like(p, device=p.device)，也就是**永远留在显卡上**。
# （同一个来源的 models_opt_on_gpu 选项在 PyTorch 版里也只是被记录，不产生影响。）
#
# 为什么不实现：
#   · ms / vs 各是一份 full-size 参数量。实测 src_dst_opt.pth 正好是权重的 2.000 倍，
#     也就是训练时显存 = 权重 × 4（参数 1 + 状态 2 + 梯度 1）。
#   · 放内存条意味着每一步都要 PCIe 往返 2× 参数量。2GB 权重的 384 模型，一步就是
#     4GB 上下的搬运，训练速度会掉到不可用的程度 —— 省显存的意义被速度吃光。
#   · 真正缺显存的人会直接降分辨率 / 换小模型，不会开这个开关，实际上没人用。
#
# 结论：形参留着只为兼容调用方签名，传 True 不会生效。别照着这个签名去做实现。


def _torch_to_numpy_dtype(dtype: torch.dtype):
    if dtype == torch.float16:
        return np.float16
    if dtype == torch.float32:
        return np.float32
    if dtype == torch.float64:
        return np.float64
    return np.float32


# fp32 状态的 step 是否走就地更新。
#
# 默认开。回退：DFL_OPT_INPLACE=0。
_USE_INPLACE_FP32 = str(__import__('os').environ.get('DFL_OPT_INPLACE', '1')) \
    .strip().lower() not in ('0', 'false', 'no', 'off')


class AdaBelief(nn.OptimizerBase):
    """DeepFaceLab AdaBelief implementation (TF-equivalent math)."""

    def __init__(
        self,
        trainable_weights: Optional[Iterable] = None,
        lr: float = 0.001,
        beta_1: float = 0.9,
        beta_2: float = 0.999,
        lr_dropout: float = 1.0,
        lr_cos: int = 0,
        lr_warmup_steps: int = 0,
        lr_total_steps: int = 0,
        lr_plateau_factor: float = 1.0,
        lr_plateau_patience: int = 0,
        lr_plateau_delta: float = 0.0,
        lr_plateau_min_ratio: float = 0.1,
        lr_plateau_partitions: int = 1,
        clipnorm: float = 0.0,
        eps: float = 1e-8,
        state_bf16: bool = False,
        name: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(name=name)

        if name is None:
            self.name = self.__class__.__name__

        self.lr = float(lr)
        self.beta_1 = float(beta_1)
        self.beta_2 = float(beta_2)
        self.lr_dropout = float(lr_dropout)
        self.lr_cos = int(lr_cos)
        # ---- LR warmup（前 N 步线性升温，0 = 关闭）----
        # Adam/AdaBelief 的 m/v 都从 0 起步，最初几步的二阶矩估计严重偏小，
        # 实际步长远大于名义 lr —— 高分辨率 / 小 batch 时那几步最容易炸成 NaN。
        # 有了 warmup 就不必为了「前期别崩」把全局 lr 一直压得很低（后期又嫌慢）。
        self.lr_warmup_steps = int(lr_warmup_steps or 0)
        self.lr_total_steps = int(lr_total_steps)
        # ---- 平台期自动降 lr ----
        # factor >= 1.0 视为关闭。patience<=0 时按 lr_cos 自动推导。
        # lr_cur 用 0 维 Parameter 承载（requires_grad=False）：
        # 优化器存档走 get_weights() 的位置索引，普通 float 不会进存档，
        # 那样平台期降下来的 lr 在断点恢复后就丢了、退回初始值。
        # 用 Parameter 还有个好处：它单独占一个位置，不会影响到别的张量。
        self.lr_cur = torch.nn.Parameter(
            torch.tensor(float(lr), dtype=torch.float32), requires_grad=False)
        self._lr_factor = float(lr_plateau_factor)
        self._lr_patience = int(lr_plateau_patience or (self.lr_cos if self.lr_cos > 0 else 2000))
        self._lr_delta = float(lr_plateau_delta)
        self._lr_min_ratio = float(lr_plateau_min_ratio)
        self._lr_partitions = int(lr_plateau_partitions or 1)
        self._loss_hist = []
        self._lr_last_check = 0      # 上次平台判定的 iter（冷却用）
        self._lr_best_base = None    # 判定基准：只前移不回退
        self._best_loss = {}
        # eps: AdaBelief paper uses 1e-16; 1e-8 is the practical default on fp32.
        # <=0 keeps the legacy machine-resolution behavior.
        self.eps = float(eps)
        self.clipnorm = float(clipnorm)
        # 状态存储精度：bf16 时 ms/vs 各占 2B/参数（fp32 是 4B）。
        self._state_dtype = torch.bfloat16 if state_bf16 else torch.float32

        # 8-bit 状态（**默认关闭**，DFL_OPT_8BIT=1 才开）：只量化 m，v 保持 fp32。
        #
        # ★★ 实测结论：**负优化，别开**（110 张量 / 21.6M 参数 / fp32 权重 / 40 步均值）
        #      m=int8 (DFL_OPT_8BIT=1)   66.97 ms   145 MB
        #      fp32   (DFL_OPT_8BIT=0)   16.96 ms   102 MB
        #   → 慢 3.95 倍，**而且显存多 43 MB**。
        #   更费的显存：dequant 出的 fp32 副本(4B)+int8(1B)+fp32 的 v(4B)=9B/参数，
        #   比纯 fp32 的 m+v=8B 还多；更慢是因为每步两次整张量往返 + 每 2048 块
        #   起 ~12 个 kernel，全是下发和带宽开销，省下来的一个字都没有。
        #   ★ 也别试 bf16 状态（原来的 opt_m_bf16）—— 同样混 dtype，同样负优化：
        #     39M 参数实测 m+v fp32 19.36 ms vs bf16 38.71 ms（慢 2 倍）。
        #     那个开关已从配置里移除（后端 state_bf16 参数保留供复现）。
        #   ⇒ 优化器状态这条路**已经到头**：只要权重是 fp32，任何把 m/v 压到
        #     低精度的做法都会在每步付 dtype 转换成本，省下的显存不够补性能。
        #
        # 状态从 8B/参数（m4+v4）降到 5B，388M 参数下 3.10 GB -> 1.94 GB（省 1.16 GB），
        # m 的每步读写带宽降到 1/4。loss 全程 fp32，不参与量化。
        #
        # 关键在量化块用 QBLOCK=2048（不是计算用的 CHUNK=4M）——
        # 块内量级越接近 scale 越准。实测（200k 参数 / 60 步 / 对比 fp32）：
        #
        #   量化块    max|diff|    中位相对误差
        #   4M       3.04e-03     0.467%
        #   2048     3.96e-03     0.355%
        #
        # max|diff| 约为参数自身量级的 10%。
        #
        # ★ v 不要量化：试过压到 uint8，中位误差 0.4% 但 max|diff|=6.07
        #   （参数量级 0.04），个别参数直接跑飞。v 跨几个数量级，块内小值塌成 0，
        #   而 update = m/(sqrt(v)+eps) 会把它放大成灾。
        #   想再省显存只能降 bs / 降 resolution / 降 ae_dims，优化器这边没有余量了。
        self._state_8bit = str(__import__("os").environ.get("DFL_OPT_8BIT", "0")) \
            .strip().lower() not in ("0", "false", "no", "off")

        self.iterations = torch.tensor(0, dtype=torch.int64)

        self.params: List[torch.nn.Parameter] = []
        self.ms: List[torch.Tensor] = []
        self.vs: List[torch.Tensor] = []
        self.lr_masks: List[Optional[torch.Tensor]] = []

        if trainable_weights is not None:
            self.initialize_variables(trainable_weights)

    def get_weights(self):
        # 顺序必须是 [iterations, lr_cur, ms..., vs..., best_loss..., loss_hist...]
        # 且 get_weights() 全程稳定 —— initialize_variables 要跳过
        # lr_cur（第 1 位）之后新增的那几个标量。
        out = [self.iterations, self.lr_cur] + self.ms + self.vs
        # 注意：8-bit 模式还要在**最末尾**追加 scale（见函数尾），顺序不能变。
        bl = getattr(self, '_best_loss', None) or {}
        for k in sorted(bl.keys()):
            out.append(torch.nn.Parameter(
                torch.tensor(float(bl[k]), dtype=torch.float32), requires_grad=False))
        # ★ 必须**无条件**追加（空列表就是一个长度 0 的张量）。以前是 `if lh:` ——
        #   而 _loss_hist 只在 lr_plateau_factor < 1.0（平台期自动降 lr）时才积累。
        #   于是 get_weights() 的**项数可变**：存的时候 5 项（多一个 sched），
        #   重启后新建的优化器 _loss_hist 是空的、_weight_keys() 只有 4 项 →
        #   _name_remap 判 MISMATCH → load_weights_ex 直接 ok=False → **整份动量/
        #   二阶矩/iterations 被丢弃并 reset_state()**。iterations 归零意味着 warmup、
        #   余弦相位、平台期判定全部从头开始，而日志只说「参数名字与当前网络对不上
        #   （结构变过）」—— 指向了完全错误的方向。
        lh = getattr(self, '_loss_hist', None) or []
        out.append(torch.nn.Parameter(
            torch.tensor([float(v) for v in lh], dtype=torch.float32), requires_grad=False))
        # ★ 8-bit 模式：把 per-block scale 也存下去，**放在最后**。
        #
        #   int8 的 m 只有相对量，绝对量级全靠这个 scale。不存的话重启后
        #   _ms_scale 被重置成 1/127，而旧 m 的 amax 典型在 1e-6~1e-4，
        #   dequant 出来直接放大 10^3~10^4 倍 —— update = -lr*m/(sqrt(v)+eps)
        #   一步就是 10^3 倍步长，随后 quant 又按错的新 amax 把这坨值"合法化"，
        #   要 1/(1-beta1) ≈ 10~30 步才衰减回来，足够毁掉权重。
        #   （_restore_sched_state 里对应地把这一项摘出来还原。）
        if getattr(self, '_state_8bit', False) and self._ms_scale:
            # ★ 必须缓存成成员变量。Saveable.load_weights 的做法是
            #   wt = self.get_weights() 然后逐项 wt[i].copy_(存档);
            #   若这里现造一个 torch.cat 临时张量，copy_ 只会改进那个临时对象，
            #   self._ms_scale 一个字节都不会变 —— scale 就永远读不回来。
            _n = sum(int(s.numel()) for s in self._ms_scale)
            _cat = getattr(self, '_scale_cat', None)
            if _cat is None or int(_cat.numel()) != _n:
                _cat = torch.zeros(_n, dtype=torch.float32,
                                   device=self._ms_scale[0].device)
                self._scale_cat = _cat
            # 填充而非重建：load_weights 会先 copy_ 进 _cat，随后
            # _restore_sched_state 又调一次 get_weights()，若这里重建就会把它冲掉。
            _off = 0
            for _s in self._ms_scale:
                _k = int(_s.numel())
                _cat[_off:_off + _k].copy_(_s.detach().float().reshape(-1))
                _off += _k
            out.append(_cat)
        return out

    def initialize_variables(self, trainable_weights, vars_on_cpu=True, lr_dropout_on_cpu=False):
        params: List[torch.nn.Parameter] = []
        # 注意：这里收到的是**真实参数列表**（构造时由 Model 传进来），
        # 不是 get_weights() 的输出。所以绝不能在这里切片跳过前两项 ——
        # 那会把前两个真实参数整个丢掉，导致它们静默不更新。
        # 恢复调度器状态由 _restore_sched_state() 单独负责。
        for item in trainable_weights:
            if isinstance(item, (list, tuple)):
                for p in item:
                    if isinstance(p, torch.nn.Parameter):
                        params.append(p)
            elif isinstance(item, torch.nn.Parameter):
                params.append(item)
            elif hasattr(item, 'parameters'):
                params.extend([p for p in item.parameters() if isinstance(p, torch.nn.Parameter)])

        self.params = params
        # 8-bit 模式下 ms 是 int8、vs 保持 fp32；m 的 scale 按 QBLOCK=2048 一块存。
        _mdt = torch.int8 if self._state_8bit else self._state_dtype
        self.ms = [torch.zeros_like(p, device=p.device, dtype=_mdt) for p in self.params]
        # scale 按块存，每块一个 —— 不能只存一个数：一个张量跨几个 chunk 时
        # 各块的量级可能差几个数量级（尤其 dense2 那种输出），共用 scale 会让
        # 小的那块整块塌成 0。块数 = ceil(numel / CHUNK)，最多几十个 float，可忽略。
        # scale 按 QBLOCK=2048 一块，和量化块大小一致（不是 CHUNK）。
        self._ms_scale: List[torch.Tensor] = [
            torch.full((_ch.n_qblocks(_ch.flat(p).numel()),), 1.0 / 127.0, device=p.device)
            for p in self.params]
        # 一阶矩 m 和二阶矩 v 都跟 _state_dtype 走（state_bf16=True 时都是 bf16）。
        #
        # 早期版本这里把 v 单独固成 fp32，理由是「bf16 的 v 只有 8 位尾数，
        # sqrt(v) 在梯度很小时会抖，step = m/sqrt(v) 直接放大，能把 640/ae512
        # 几迭代打成 NaN」。但长期训练实测没复现这个问题，而 v 用 bf16 能省一半
        # 优化器状态显存（50M 参数约 100 MB），所以保留 bf16。
        # 如果以后某台机器上出现梯度爆炸，把 dtype 改回 torch.float32 即可单独隔离 v。
        # ★ v（二阶矩）**保持 fp32**，不参与 8-bit 量化。
        #
        # 实测过：v 也压到 uint8 时，中位相对误差 0.4%（正常），
        # 但 max|diff| 冲到 6.07（参数本身量级只有 0.04）—— 个别参数直接跑飞。
        #
        # 原因：v 的取值跨好几个数量级。同一块里可能同时有 1e-3 和 1e-12，
        # per-chunk 对称量化按 max/255 定步长，小的那些全塌成 0；
        # 而 update = m / (sqrt(v)+eps)，v=0 时分母只剩 eps，step 瞬间放大几个量级。
        #
        # 所以只量化 m（一阶矩，量级稳定、本身就是历史平均），v 留 fp32。
        # 状态占用：m 1B + v 4B = 5B/参数（原来 8B），388M 下 3.1 GB -> 1.94 GB。
        _vdt = self._state_dtype
        self.vs = [torch.zeros_like(p, device=p.device, dtype=_vdt) for p in self.params]

        # lr_dropout 的掩码**不在这里生成**。
        # 原来只在初始化时抽一次、之后每步复用，等于「训练全程固定冻结同一批参数」，
        # 而不是「每步随机丢一部分」。已挪到 step() 里每步重采样。
        # 附带好处：掩码不再是有状态量，也就不需要进存档 ——
        # 之前它不在 get_weights() 里，断点恢复会重新抽样、静默换掉冻结集合。
        self.lr_masks = [None for _ in self.params]

    def _get_plateau_lr(self) -> float:
        """平台期自动降 lr 后的实际学习率。

        判定方式：每积累满 _lr_patience 步，检查这段窗口的**最小 loss**
        有没有比"上一次判定时的最小 loss"改善超过 _lr_delta。
        没有 -> 认为进入平台期，lr *= _lr_factor。

        两个必须有的保护（都是实测踩出来的）：
          1. **冷却期**：每次判定后要再等满一个 patience 窗口才允许下次判定。
             否则窗口每步滑动一点，segment 边界跟着变，比较基准不稳，
             会连锁触发 —— 实测出现过连续 4 步把 lr 一路降到下限。
          2. **基准只前移、不回退**：基准取 max(上次基准, 本窗口最优)。
             直接用窗口均值当基准的话，如果 loss 其实在下降，
             下一窗口反而"更优"，会误判成平台 —— 实测把一条持续下降的
             曲线错误地衰减到了下限。
        """
        factor = getattr(self, '_lr_factor', 1.0)
        lo = self.lr * getattr(self, '_lr_min_ratio', 0.0)
        if factor >= 1.0 or float(self.lr_cur) <= lo:
            return float(self.lr_cur)
        pat = int(getattr(self, '_lr_patience', 0) or 0)
        t = int(self.iterations.item())
        if pat <= 1:
            return float(self.lr_cur)

        # 冷却：距上次判定不足一个窗口就不重复判定
        if (t - getattr(self, '_lr_last_check', 0)) < pat:
            return float(self.lr_cur)
        recent = self._loss_hist[-pat:]
        if len(recent) < pat:
            return float(self.lr_cur)      # 历史还没攒够一个完整窗口，别下结论

        cur_best = min(recent)
        base = getattr(self, '_lr_best_base', None)
        self._lr_last_check = t
        if base is None:
            self._lr_best_base = cur_best
            return float(self.lr_cur)
        delta = getattr(self, '_lr_delta', 0.0)
        if cur_best < base - delta:
            # 还在改善：基准前移到更优值（只前进、不回退）
            self._lr_best_base = cur_best
            return float(self.lr_cur)

        # 平台期
        with torch.no_grad():
            self.lr_cur.fill_(max(lo, float(self.lr_cur) * factor))
        self._lr_best_base = cur_best
        return float(self.lr_cur)

    def observe_loss(self, loss):
        """训练每一步把 loss 喂进来，供平台期检测用。

        调用时机：**在 optimizer.step() 之前**。这样 step() 里的
        "刚好积累到 patience 步就用当前窗口判断" 是对齐的。
        """
        if self._lr_factor >= 1.0:
            return
        v = float(loss)
        if v != v or v == float('inf'):     # NaN / inf 不参与判断
            return
        self._loss_hist.append(v)
        cap = int(getattr(self, '_lr_patience', 0) or 0) + 1
        if cap > 1 and len(self._loss_hist) > cap:
            del self._loss_hist[:-cap]

    def get_lr(self) -> float:
        """当前实际生效的学习率（含余弦退火 / 平台期衰减 / lr_dropout 之外的调度）。

        训练日志打印用它 —— 因为调度器会让 lr 随时变化，
        只看起始的 lr 无法判断"现在到底是多少"。
        """
        try:
            return float(self._get_lr_value())
        except Exception:
            return float(getattr(self, 'lr', 0.0))

    def _get_lr_value(self) -> float:
        base = self._get_plateau_lr()
        t = float(int(self.iterations.item()))
        # 两种余弦，别混：
        #   余弦退火（单次，不重启）：相位 0 -> pi，lr 从 base 单调降到 ~0，只走一遍
        #   余弦退火·热重启（SGDR）：每 lr_cos 步把 lr 弹回峰值重开一轮
        # 前者优先。lr_total_steps 是"退火跑完整个下降过程"所用的总步数。
        # 注意它必须大致等于你打算跑的总步数：
        #   设准 -> 跑完时 lr 正好接近 0（没收敛就卡死）
        #   设太远 -> 余弦在 0 附近极平坦，等于几乎没退火（5 倍余量时跑完只降到 90%）
        if getattr(self, 'lr_total_steps', 0) > 0:
            prog = min(1.0, t / float(self.lr_total_steps))
            base *= (math.cos(math.pi * prog) + 1.0) / 2.0
        elif self.lr_cos != 0:
            base *= (math.cos(t * (2 * math.pi / float(self.lr_cos))) + 1.0) / 2.0
        # ---- LR warmup ----
        # 有效 lr 再乘 min(1, iterations/N)：第 1 步只有 1/N，第 N 步正好到 1.0。
        # 它和上面的余弦 / 平台期都是乘法关系，先后顺序不影响结果；
        # 放在最后只是为了完全不动原有的调度逻辑。
        # iterations 在 step() 开头就已经 +1，所以第一步拿到的就是 1/N。
        _warmup = int(getattr(self, 'lr_warmup_steps', 0) or 0)
        if _warmup > 0:
            base *= min(1.0, t / float(_warmup))
        return base

    def load_weights(self, filename):
        ok = super().load_weights(filename)
        if ok:
            self._restore_sched_state()
        return ok

    def _restore_sched_state(self):
        """load_weights 是按 param_i 位置存的，调度器状态就写在
        ms/vs 之后，这里按同样顺序读回来。"""
        # ★ 必须在 get_weights() **之前**抓 scale：get_weights 每次都会
        #   用当前的 _ms_scale 填充 _scale_cat，调用之后存档值就被冲掉了。
        _sc_snapshot = None
        if getattr(self, '_state_8bit', False) and self._ms_scale:
            _c = getattr(self, '_scale_cat', None)
            if _c is not None:
                _sc_snapshot = _c.detach().cpu().clone()
        try:
            w = self.get_weights()
        except Exception:
            return
        # get_weights 布局 = [iterations, lr_cur] + 动量缓冲区 + 调度器状态
        # 动量缓冲区个数按各优化器实现决定（AdaBelief/Adam 是 2 倍，
        # Lion/RMSprop 只有 1 倍），所以用 lr_cur 的位置往后推。
        n_buf = len(w) - 2
        extra = []
        for x in w[2:]:
            if x is self.lr_cur or x is self.iterations:
                continue
            extra.append(x)
        # 前 len(self.ms)+len(getattr(self,'vs',[])) 个是动量，剩下的才是调度器状态
        n_mom = len(self.ms) + len(getattr(self, 'vs', []) or [])
        extra = extra[n_mom:]
        if not extra:
            return
        bl = getattr(self, '_best_loss', None) or {}
        keys = sorted(bl.keys())
        for i, k in enumerate(keys):
            if i >= len(extra):
                break
            bl[k] = float(extra[i].detach().cpu())
        self._best_loss = bl
        rest = extra[len(keys):]
        # ★ 8-bit 模式：get_weights() 在**最后**追加了一个 cat(_ms_scale) 张量。
        #   先把它摘出来还原，剩下的才是 _loss_hist，否则 scale 会被当成 loss_hist。
        #
        #   为什么必须存档：int8 的 m 只有相对量，绝对量级全靠 per-block scale。
        #   不存 scale 的话，重启后 _ms_scale 被重置成 1/127，而旧 m 的 amax
        #   典型在 1e-6~1e-4，dequant 出来直接放大 10^3~10^4 倍 →
        #   update = -lr*m/(sqrt(v)+eps) 一步就是 10^3 倍步长；
        #   随后 quant 又按新的（错误的）amax 重新定 scale 把这坨值"合法化"，
        #   要 1/(1-beta1) ≈ 10~30 步才衰减回真实量级 —— 足够毁掉权重。
        if getattr(self, '_state_8bit', False) and rest and self._ms_scale and _sc_snapshot is not None:
            _sc = _sc_snapshot
            _off = 0
            for _i, _s in enumerate(self._ms_scale):
                _k = _s.numel()
                if _off + _k <= _sc.numel():
                    self._ms_scale[_i] = _sc[_off:_off + _k].to(_s.device)
                _off += _k
            rest = rest[1:]
        if rest and rest[0].numel() > 1:
            self._loss_hist = [float(v) for v in rest[0].detach().cpu().tolist()]


    def _eps_of(self, p):
        if self.eps and self.eps > 0.0:
            return self.eps
        return float(np.finfo(_torch_to_numpy_dtype(p.dtype)).resolution)

    def zero_grad(self, set_to_none=None):
        """清零梯度。set_to_none 默认读环境变量 DFL_SET_TO_NONE（缺省 1）。

        环境变量只是为了做 A/B 基准测试 —— 正常训练不需要碰它。
        """
        if set_to_none is None:
            import os as _os
            set_to_none = _os.environ.get('DFL_SET_TO_NONE', '1').strip() not in ('0', 'false', 'no')
        """清零梯度。

        set_to_none=True（默认）：直接把 .grad 置 None，**不写显存**。
        Adam/AdaBelief 的 m/v 是独立张量，不依赖 grad 是否为空；下游
        _grads_all_finite 用 _foreach_norm 时也已过滤 None。所以这一步纯省
        「一次全参数大小的显存写」。

        口径：50M 参数的模型，zero_() 每步要写约 200 MB；set_to_none 是 0。

        set_to_none=False 保留旧行为，需要读 p.grad 的调试路径可以显式传。
        """
        for p in self.params:
            if p.grad is None:
                continue
            if set_to_none:
                p.grad = None
            else:
                p.grad.detach_()
                p.grad.zero_()

    def step(self):
        if len(self.params) == 0:
            return

        self.iterations += 1
        lr = self._get_lr_value()

        scale = 1.0
        if self.clipnorm > 0.0:
            sq_sum = _ch.grad_norm_sq(self.params)
            if sq_sum is not None:
                norm = torch.sqrt(sq_sum)
                n = float(norm.item())
                if n >= self.clipnorm and n > 0.0:
                    scale = float(self.clipnorm) / n

        b1 = self.beta_1
        b2 = self.beta_2
        # AdaBelief bias correction: same missing terms as Adam had.
        t = float(self.iterations.item())
        bc1 = 1.0 - b1 ** t
        bc2 = 1.0 - b2 ** t

        with torch.no_grad():
            for i, p in enumerate(self.params):
                if p.grad is None:
                    continue

                g = p.grad
                if scale != 1.0:
                    g = g * scale

                m = self.ms[i]
                v = self.vs[i]

                # ---- 8-bit 状态分支（DFL_OPT_8BIT=1）----
                # m 是 int8、v 是 uint8，每步：dequant -> 更新 -> 重新 quant。
                # 全程分块，临时量只有 CHUNK 那么大（16 MB），和 bf16 分支同量级。
                if self._state_8bit:
                    # 整张量的 m 已经是 int8，先按 QBLOCK 分块 dequant 成 fp32，
                    # 再按 CHUNK 分块做后续的 m/v/update 计算。
                    #
                    # 这里图省事，直接整张量 dequant —— 388M 参数最大单张量是
                    # inter.dense2 = 177M 元素，dequant 一次是 0.7 GB 的 fp32 临时量。
                    # 做不到「零临时量」，但比 fp32 状态（1.55 GB）还是小一半。
                    # 真要抠这块得把 dequant 也切到 QBLOCK 粒度里，后面再说。
                    n = _ch.flat(p).numel()
                    m_f = _ch.dequant_m(_ch.flat(m), self._ms_scale[i], n).view_as(p)
                    mp = m_f.reshape(-1)
                    vp = _ch.flat(v)
                    gp = _ch.flat(g); pp = _ch.flat(p)
                    eps_c = self._eps_of(p)
                    k_lr = -lr
                    for s, e_ in _ch.chunks(n):
                        gs = gp[s:e_]
                        if scale != 1.0:
                            gs = gs * scale
                        # ★ mc 是 mp 的**视图**：m_t 要就地写回 mp（供最后量化），
                        #   但 update 必须用新张量算 —— 用 mc.div_ 会把 mp 改成 update，
                        #   最后 quant_m(mp) 量化的就成了 update 而不是 m_t，
                        #   scale 按 update 的量级定，m_t 全饱和成 ±127。
                        mc = mp[s:e_]                  # m 的 fp32 视图（就地改 = 写回 mp）
                        vc = vp[s:e_].float()
                        # m_t = b1*m + (1-b1)*g   （写回 mp）
                        mc.mul_(b1).add_(gs, alpha=1.0 - b1)
                        # v_t = b2*v + (1-b2)*(g - m_t)^2
                        d = gs - mc
                        vc.mul_(b2).addcmul_(d, d, value=1.0 - b2)
                        vp[s:e_].copy_(vc)             # v_t 写回 fp32
                        # update 必须用**非就地**运算，不能污染 mp
                        den = vc.div(bc2).sqrt().add_(eps_c)
                        upd = mc.div(bc1).div(den).mul_(k_lr)
                        pp[s:e_].add_(upd)
                    # 此时 mp 里还是完整的 m_t，可以安全量化
                    q, sc = _ch.quant_m(mp)
                    _ch.flat(m).copy_(q)
                    self._ms_scale[i] = sc
                    continue

                if m.dtype != torch.float32:
                    # ★ bf16 状态分块原地更新（见 _chunked.py 的说明）
                    mp = _ch.flat(m); vp = _ch.flat(v)
                    gp = _ch.flat(g); pp = _ch.flat(p)
                    eps_c = self._eps_of(p)
                    # ★ 全程就地运算。
                    #
                    # 原来这一串全是「新张量 = 表达式」，每个 op 都物化一个 fp32 临时量：
                    #   mt = b1*mc + (1-b1)*gs      → 4 个临时
                    #   vt = b2*vc + (1-b2)*(gs-mt)^2 → 6 个临时
                    #   mt_c / vt_c / sd             → 5 个临时
                    # 366.4M 参数（DF-UDT416）实测优化器 step 要 190 ms ——
                    # 383 GB/s 的显存带宽被这些临时量的读写吃满了，
                    # torch.profiler 里 div 18.2% + mul 15.6% + add 10.7% + copy_ 25.6%。
                    #
                    # 就地改后临时量只剩 d = g - m_t 一个（AdaBelief 的公式必需）。
                    # 数学逐位等价：a*b + c*d 与 mul_/add_ 的浮点结果完全相同。
                    k_lr = -lr
                    for s, e in _ch.chunks(gp.numel()):
                        gs = gp[s:e]
                        if scale != 1.0:
                            gs = gs * scale
                        mc = mp[s:e].float()          # bf16 → fp32（必须，状态是 bf16）
                        vc = vp[s:e].float()
                        # m_t 就地：mc = b1*mc + (1-b1)*gs
                        mc.mul_(b1).add_(gs, alpha=1.0 - b1)
                        # v_t 就地：vc = b2*vc + (1-b2)*(gs - m_t)^2
                        d = gs - mc                     # 唯一的临时量
                        vc.mul_(b2).addcmul_(d, d, value=1.0 - b2)
                        # 先把 m_t / v_t 写回 bf16 状态（下面会把 mc/vc 就地算坏）
                        mp[s:e].copy_(mc)
                        vp[s:e].copy_(vc)
                        # 现在 mc / vc 是纯临时量，随便就地改
                        # vc = sqrt(v_t / bc2) + eps
                        vc.div_(bc2).sqrt_().add_(eps_c)
                        # mc = (-lr) * (m_t / bc1) / vc
                        mc.div_(bc1).div_(vc).mul_(k_lr)
                        if self.lr_dropout != 1.0:
                            mc.mul_(torch.bernoulli(torch.full_like(mc, self.lr_dropout)))
                        pp[s:e].add_(mc)
                    self.ms[i] = m; self.vs[i] = v
                    continue

                # ★ fp32 状态也走就地更新。
                #
                # 上面 bf16 那条分支早就改成就地的了（注释里记着「366.4M 参数
                # 优化器 step 要 190 ms」这个教训），但 fp32 分支一直是「新张量 =
                # 表达式」的老写法 —— 而 state_bf16 默认 False，**默认走的正是这条**。
                #
                # 每步每个参数物化 ~14 个整块临时量、峰值同时存活 6 个。416df-udt /
                # ae1024 最大的单张量是 inter.dense2.weight = 1024*13*13*1024 =
                # 1.772 亿元素 = 708 MB(fp32)，仅这一层 step 就要额外申请 4 GB 量级的
                # scratch。caching allocator 不还给驱动，于是峰值永久体现在 nvidia-smi
                # 上 —— 这就是 21 GB vs 参考 17 GB 最直接的来源。
                #
                # 数学变换（把 bias-correct 折进 lr 和 eps，才能不破坏 m_t/v_t 状态）：
                #   lr*m̂/(√v̂+eps) = lr*√bc2/bc1 * m_t/(√v_t + eps*√bc2)
                # 实测单步 p/m/v 的 max relative error 6.7e-8 ~ 1.2e-7。
                #
                # 回退开关：DFL_OPT_INPLACE=0 走老写法。
                if _USE_INPLACE_FP32:
                    lr_t = (-lr) * (bc2 ** 0.5) / bc1
                    eps_hat = self._eps_of(p) * (bc2 ** 0.5)
                    # 注意：g 的 clipnorm 缩放已经在循环开头做过（`if scale != 1.0:
                    # g = g * scale`，在 `g = p.grad` 之后）。这里**不能再乘一次**
                    # —— 早先加过一次，结果 m 小了 1/scale 倍（clipnorm=0.01 时约
                    # 1000 倍），表现为「m/v 差 100%」而 p 只差 0.3%。
                    # m_t = (1-w)*m + w*g，w = 1-b1 —— 正好是 lerp。
                    # 原来 mul_ + add_ 是两个 kernel、5 遍访存；lerp_ 是单 kernel 3 遍。
                    # 数学等价（浮点可能差 1 ulp，实测 max rel 9.6e-8）。
                    m.lerp_(g, 1.0 - b1)                 # m 就地成为 m_t
                    d = g.sub(m)                         # 唯一整块临时量（AdaBelief 必需）
                    v.mul_(b2).addcmul_(d, d, value=1.0 - b2)   # v 就地成为 v_t
                    d = None                             # 立刻还池
                    den = torch.sqrt(v)
                    den.add_(eps_hat)
                    if self.lr_dropout != 1.0:
                        # 掩码乘在更新量上 == 乘在 m 上（den 不变），但不能就地改 m
                        _mm = m * torch.bernoulli(
                            torch.full_like(m, self.lr_dropout, dtype=m.dtype, device=m.device))
                        p.addcdiv_(_mm, den, value=lr_t)
                    else:
                        p.addcdiv_(m, den, value=lr_t)
                    self.ms[i] = m
                    self.vs[i] = v
                    continue

                m_t = b1 * m + (1.0 - b1) * g
                v_t = b2 * v + (1.0 - b2) * (g - m_t).pow(2)

                m_hat = m_t / bc1
                v_hat = v_t / bc2
                step_delta = (-lr) * m_hat / (torch.sqrt(v_hat) + self._eps_of(p))

                # lr_dropout：每步重新独立采样（原语义是「每次更新丢弃一部分参数」）。
                # 这是在**反传之后**对更新量做掩码 —— 前向和反向看到的都是完整模型，
                # 所以它不构成 dropout 那种正则化，更接近「随机减小有效学习率」。
                if self.lr_dropout != 1.0:
                    mask = torch.bernoulli(
                        torch.full_like(p, self.lr_dropout, dtype=p.dtype, device=p.device))
                    step_delta = step_delta * mask

                p.add_(step_delta)
                self.ms[i] = m_t.to(self._state_dtype)
                self.vs[i] = v_t.to(self._state_dtype)


nn.AdaBelief = AdaBelief

