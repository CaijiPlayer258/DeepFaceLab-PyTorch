import math
from typing import Iterable, List, Optional

import numpy as np
import torch
from . import _chunked as _ch

from core.leras import nn

# 说明：vars_on_cpu / lr_dropout_on_cpu 两个形参故意不实现、也不打算修 ——
# 详见 core/leras/optimizers/AdaBelief.py 顶部的长注释。


def _torch_to_numpy_dtype(dtype: torch.dtype):
    if dtype == torch.float16:
        return np.float16
    if dtype == torch.float32:
        return np.float32
    if dtype == torch.float64:
        return np.float64
    return np.float32


# fp32 状态的 step 是否走就地更新。默认开，DFL_OPT_INPLACE=0 回退。
_USE_INPLACE_FP32 = str(__import__('os').environ.get('DFL_OPT_INPLACE', '1')) \
    .strip().lower() not in ('0', 'false', 'no', 'off')


class Adam(nn.OptimizerBase):
    """Adam optimizer (TF-equivalent math).

    Supports:
      - global clipnorm
      - lr_cos schedule
      - lr_warmup (前 N 步线性升温)
      - lr_dropout (fixed Bernoulli mask per weight tensor)
    """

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
        # eps: standard Adam uses 1e-8.  <=0 keeps the legacy behavior
        # (machine resolution of the dtype, 1e-6 for fp32).
        self.eps = float(eps)
        self.clipnorm = float(clipnorm)
        self._state_dtype = torch.bfloat16 if state_bf16 else torch.float32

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
        # ★ m 和 v 的 dtype 必须分开：
        #   m（一阶矩）是梯度的 EMA，动态范围小，bf16 完全够用
        #     （实测 2000 步二次目标：loss 轨迹几乎重合，末态 |w| 差 0.7%，还快 16%）；
        #   v（二阶矩）是梯度平方的 EMA，动态范围大得多，bf16 存会出大事 ——
        #     见 Model_pytorch.py 里那段停用记录：sqrt(v) 抖动 -> step 被放大 ->
        #     激活从 8.8 涨到 136+ -> sigmoid 饱和 -> 输出恒 1.0，模型永久报废。
        #   所以 v **永远 fp32**，不跟 _state_dtype 走。
        self.ms = [torch.zeros_like(p, device=p.device, dtype=self._state_dtype) for p in self.params]
        # 二阶矩**固定 fp32**：bf16 的 v 精度只有 8 位尾数，sqrt(v) 在梯度很小时会抖，
        # step = m/sqrt(v) 直接放大 —— 实测能把 640/ae512 的模型几迭代打成 NaN。
        self.vs = [torch.zeros_like(p, device=p.device, dtype=torch.float32) for p in self.params]  # 恒 fp32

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
        if rest and rest[0].numel() > 1:
            self._loss_hist = [float(v) for v in rest[0].detach().cpu().tolist()]


    def _eps_of(self, p):
        """eps used in the denominator.  eps<=0 -> legacy machine resolution."""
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
        # Adam bias correction (Kingma & Ba).  Without it the first
        # ~2000 steps run at up to 6.5x the nominal lr -- the old code
        # was not 'TF-equivalent', it was missing this term entirely.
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
                if m.dtype != torch.float32:
                    # ★ bf16 状态分块原地更新（见 _chunked.py 的说明）
                    mp = _ch.flat(m); vp = _ch.flat(v)
                    gp = _ch.flat(g); pp = _ch.flat(p)
                    eps_c = self._eps_of(p)
                    for s, e in _ch.chunks(gp.numel()):
                        gs = gp[s:e]
                        if scale != 1.0:
                            gs = gs * scale
                        mc = mp[s:e].float(); vc = vp[s:e].float()
                        mt = b1 * mc + (1.0 - b1) * gs
                        vt = b2 * vc + (1.0 - b2) * gs.pow(2)
                        mt_c = mt / bc1
                        vt_c = vt / bc2
                        sd = (-lr) * mt_c / (torch.sqrt(vt_c) + eps_c)
                        if self.lr_dropout != 1.0:
                            sd = sd * torch.bernoulli(torch.full_like(sd, self.lr_dropout))
                        pp[s:e].add_(sd)
                        mp[s:e].copy_(mt); vp[s:e].copy_(vt)
                    self.ms[i] = m; self.vs[i] = v
                    continue

                # ★ fp32 状态走就地更新（与 AdaBelief 同一处改动的理由见那边注释）。
                #   lr*m̂/(√v̂+eps) = lr*√bc2/bc1 * m_t/(√v_t + eps*√bc2)
                # Adam 比 AdaBelief 还省：没有 (g-m_t) 那个必需的临时量。
                if _USE_INPLACE_FP32:
                    lr_t = (-lr) * (bc2 ** 0.5) / bc1
                    eps_hat = self._eps_of(p) * (bc2 ** 0.5)
                    # g 的 clipnorm 缩放已在循环开头做过，这里不能再乘一次。
                    # m_t = (1-w)*m + w*g，w = 1-b1 —— lerp_ 是单 kernel 3 遍访存，
                    # 原来 mul_ + add_ 是 5 遍。数学等价（差 1 ulp 量级）。
                    m.lerp_(g, 1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    den = torch.sqrt(v)
                    den.add_(eps_hat)
                    if self.lr_dropout != 1.0:
                        _mm = m * torch.bernoulli(
                            torch.full_like(m, self.lr_dropout, dtype=m.dtype, device=m.device))
                        p.addcdiv_(_mm, den, value=lr_t)
                    else:
                        p.addcdiv_(m, den, value=lr_t)
                    self.ms[i] = m
                    self.vs[i] = v
                    continue

                m_t = b1 * m + (1.0 - b1) * g
                v_t = b2 * v + (1.0 - b2) * g.pow(2)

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
                self.vs[i] = v_t.to(torch.float32)      # 恒 fp32：v 存 bf16 会毁模型


nn.Adam = Adam
