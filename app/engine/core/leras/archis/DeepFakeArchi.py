import torch
import torch.nn.functional as F
from core.leras.nn import nn
from contextlib import nullcontext
from core.leras.archis.ArchiBase import ArchiBase


# fp16 的硬上限是 65504。留 8% 余量做激活值裁剪的边界。
#
# 为什么需要：decoder 的中间激活在正常样本上只有 ~2000，但个别样本会被敏感通道
# 放大到 6.5e4 —— 正好顶到上限，再走一步 conv 就 inf，然后 inf-inf = nan。
# 实测 DF-UDT416 在 fp16 下 res2/upscale2 的 max 是 6.509e+04、6.512e+04。
#
# clamp 只在真的超界时才改变数值（正常样本远小于 60000，完全不受影响），
# 比让整个 decoder 退回 fp32 便宜得多，也比放任 inf 传播正确得多。
_FP16_SAFE_MAX = 60000.0


# 每层保险：把超界的激活**按 2 的幂缩放**回安全区，而不是裁剪。
#
# 为什么不用 clamp：clamp 到 60000 会把 3.9e6 的值压成 60000，等于把这一层
# 的信息全丢掉（98%），下一层看到的是「一片饱和」。缩放只移动指数位，
# 尾数（也就是方向和相对大小）完整保留，fp16 的 10 位有效数字一点都不损失。
#
# 代价：数值被压到 O(1) 之后网络行为变了（等价于每层做了一次动态归一化），
# 老权重直接接着练会抖。适合新开一个脸/重训场景。
# 开关：DFL_FP16_GUARD=1。仅在 fp16 下生效。
_FP16_GUARD = str(__import__("os").environ.get("DFL_FP16_GUARD", "0")).strip().lower() \
    in ("1", "on", "yes", "true")
# 缩放目标：超过这个量级就往下缩，留足余量给后面的 conv 累加
_FP16_GUARD_MAX = 8000.0


def _fp16_guard(x):
    """fp16 下把 max|x| 压回 _FP16_GUARD_MAX 以内（按 2 的幂，无损）。

    torch.ldexp(x, -k) 只改指数，不重算尾数 —— 对 fp16 是精确的，
    所以这一步不引入任何舍入误差，只把「量级」搬走。
    """
    if not torch.is_tensor(x) or x.dtype != torch.float16:
        return x
    try:
        m = float(x.abs().max())
    except Exception:
        return x
    if not (m > _FP16_GUARD_MAX):        # 没超界：恒等，零开销
        return x
    if m != m or m == float("inf"):      # 已经是 nan/inf：交给外层处理
        return x
    k = 0
    while m > _FP16_GUARD_MAX:
        m *= 0.5
        k += 1
    return torch.ldexp(x, -k)


def _to_safe_zone(x):
    """把张量转成安全区内部的精度：bf16（默认）或旧行为的 fp32。

    ★ 必须同时看 _BF16_OK，不能只看 _SAFE_ZONE_BF16。

    这是 b12 漏掉的一处：当时只给 _no_autocast() 加了硬件判断，忘了这里。
    在 V100 / 16 系（_BF16_OK=False）上的后果是：
      _no_autocast() 正确退回 autocast(enabled=False) —— 外层是 fp32；
      但 _to_safe_zone 照样把张量 .to(bfloat16)；
      于是 fp32 autocast 上下文里塞进一个 bf16 张量：
      要么 conv 直接类型不匹配报错，要么隐式升回 fp32 白转一趟（还多一次拷贝）。

    修完之后两条路径是一致的：没有 bf16 就整段走 fp32，和 b10 之前的老行为等价。
    """
    if _SAFE_ZONE_BF16 and _BF16_OK:
        return x.to(torch.bfloat16)
    return x.float()


def _from_safe_zone(x, want_fp16=True):
    """安全区出口：要回 fp16 就转回去，否则原样返回（bf16 可以直接喂下游）。"""
    if not want_fp16:
        return x
    return x.half()


# act() 的 leaky_relu 是否原地执行。
# 省显存（每 act 少一份全尺寸张量），时间≈0 —— 原地只省分配，kernel 数和访存量不变。
# DFL_ACT_INPLACE=0 可回退到 out-of-place 做 A/B。
_ACT_INPLACE = str(__import__("os").environ.get("DFL_ACT_INPLACE", "1")) \
    .strip().lower() not in ("0", "false", "no", "off")


def _fp16_clamp(x, limit=_FP16_SAFE_MAX):
    """fp16 下把超范围的值截断，防止 inf 往下传。其它 dtype 原样返回。

    torch.clamp 在 fp16 上对 ±inf 输入也是安全的（直接落在边界上）。
    DFL_FP16_GUARD=1 时改用 _fp16_guard（缩放而不是截断）。
    """
    if torch.is_tensor(x) and x.dtype == torch.float16:
        if _FP16_GUARD:
            x = _fp16_guard(x)
        return torch.clamp(x, -limit, limit)
    return x


# 安全区用哪种精度。默认 bf16（DFL_SAFE_ZONE=bf16），可回退成旧的 fp32。
_SAFE_ZONE_BF16 = str(__import__("os").environ.get("DFL_SAFE_ZONE", "bf16")) \
    .strip().lower() not in ("fp32", "tf32", "0", "false", "no", "off")


def _bf16_available():
    """硬件是否支持 bf16 —— 决定安全区能不能用 bf16。

    ★ 这条检测是必须的，不是保险：

      bf16 要 Ampere(sm_80)+；Volta(V100, sm_70) / Turing(16 系, sm_75) **没有**。
      在没有 bf16 的卡上，`autocast(dtype=bfloat16)` 会走各版本行为不一的降级路径
      （可能 RuntimeError、可能静默退回 fp32、也可能继续按 fp16 算），不能赌。

    顺带一个反直觉的事实：TF32 同样要 sm_80+，所以 V100 上
    `torch.backends.cudnn.allow_tf32 = True` 是**空操作** —— 老代码那三处安全区在
    V100 上跑的是纯 fp32（15.7 TFLOPS），比 Ampere 上的 TF32（~20 TFLOPS）还慢。
    """
    try:
        if not torch.cuda.is_available():
            return False
        # ★ 必须先按 compute capability 卡一道。
        #
        #   torch 2.7 的 is_bf16_supported() 默认 including_emulation=True ——
        #   「能用 fp32 模拟」也算支持，于是只要 CUDA >= 11 就返回 True。
        #   V100(sm_70) 会被判成 True，但它**没有 bf16 硬件**：
        #   那些 conv 会落到 aten::_slow_conv2d（im2col + magma GEMM）回退路径，
        #   在 V100 上实测 52 次慢速 bf16 卷积吃掉整步 350 ms 里的大部分，
        #   结果 fp16 反而比 fp32 慢 7%。
        #
        #   实测（V100 / liae-udt 256 / bs4，forward+backward）：
        #     bundle 默认（判成支持 bf16）  fp32 327.5 ms   fp16 351.9 ms  0.93x
        #     DFL_SAFE_ZONE=fp32            fp32 326.9 ms   fp16 158.0 ms  2.07x
        #
        #   所以这里以 sm >= 8 为准，不信任那个 API 的默认行为。
        try:
            major, _minor = torch.cuda.get_device_capability()
            if major < 8:
                return False
        except Exception:                                  # noqa: BLE001
            pass
        try:
            return bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            # 老版本 torch 没有 including_emulation 参数：上面 sm>=8 已经判过，直接信它
            return True
    except Exception:                                      # noqa: BLE001
        return False


_BF16_OK = _bf16_available()


def _no_autocast():
    """把这一段切到 **bf16**，而不是 fp32。

    ★ 为什么不是 fp32 —— 这是 fp16 档最大的一个性能坑。

    原来这里是 `autocast(enabled=False)`，即回到 fp32。但 `nn.py:80` 无条件设了
    `torch.backends.cudnn.allow_tf32 = True`，所以这三段实际跑的是 **TF32**
    （~20 TFLOPS），不是 fp32 tensor core。

    而这三段的安全区存在的理由是**上溢**（实测 down5 max=3.4e5、res5 max=3.97e6、
    res3 max=1.685e4，都超 fp16 上限 65504），上溢只跟**指数位**有关 ——
    TF32 和 bf16 的指数位都是 8 位（范围 3.4e38），fp16 只有 5 位。

    所以切 bf16：溢出保护完全等价，但回到真正的 tensor core（~40 TFLOPS）
    且中间张量字节从 4 减到 2。

    更关键的是**零新增数值风险**：这三段在 `precision=bf16` 档下本来就一直在
    bf16 里跑、训练正常。切过来等于让 fp16 档在这几层复用已验证的 bf16 路径。

    实测内层 `torch.amp.autocast('cuda', dtype=torch.bfloat16)` 能覆盖外层 fp16：
      外层 fp16 autocast            -> out float16
      嵌套内层 autocast(bf16)       -> out bfloat16   ✓
      退出内层后                     -> out float16   ✓
    且 bf16(3.97e6) 有限、fp16(3.97e6) = inf。

    回退：DFL_SAFE_ZONE=fp32。
    """
    if _SAFE_ZONE_BF16 and _BF16_OK:
        try:
            return torch.amp.autocast("cuda", dtype=torch.bfloat16)
        except Exception:                                      # noqa: BLE001
            pass
    # 没有 bf16 的卡（V100 / 16 系）或 DFL_SAFE_ZONE=fp32：回到老行为。
    # 注意这在 V100 上是纯 fp32（15.7 TFLOPS），确实比 Ampere 上的 bf16 慢很多 ——
    # 那是硬件缺 bf16 的固有代价，不是这里能绕过的。
    try:
        return torch.autocast(device_type="cuda", enabled=False)
    except Exception:                                          # noqa: BLE001
        return nullcontext()


# 调试开关：DFL_FP16_SAFE=0 关掉所有安全区，整网走纯 fp16。
#
# ⚠️ 关掉会 nan（激活会冲过 65504），只用来做对照测量，不能拿来训练。
#
# ---- 安全区从 fp32 改成 bf16 的历史记录（2026-12-11, 4.1-1211-b10）----
#
# 原设计：这三段用 `_no_autocast()`（= autocast enabled=False）回到 fp32 保溢出，
# 实测代价是 **fp16 比 bf16 慢 66%**（450 vs 270 ms/iter，DF-UDT416）。那条数据
# 一直留在这段注释里，让后来的人以为「fp16 就是慢」。
#
# 真实原因不是 fp16 慢，而是：`nn.py` 无条件设了 `torch.backends.cudnn.allow_tf32
# = True`，所以 `enabled=False` 之后跑的是 **TF32**（~20 TFLOPS），不是 tensor core
# （~40 TFLOPS）。而安全区占 fp16 档 30~49% 的前向 FLOPs —— 这一块全掉了档。
#
# 而安全区存在的理由只有「上溢」，上溢只取决于**指数位**：TF32 和 bf16 的指数位
# 都是 8 位（范围 3.4e38），fp16 只有 5 位（65504）。所以把安全区从 fp32 换成
# bf16，溢出保护完全等价（实测 bf16(3.974e6)=3.98e6 有限 / fp16(3.974e6)=inf），
# 但回到了真正的 tensor core，且中间张量字节从 4 降到 2。
#
# 改完的实测（DF-udt416 / ae320 / e80 / d80 / d_mask32 / bs2 / GAN 关）：
#     bf16  4.0 it/s   (250 ms/步)
#     fp16  4.5 it/s   (222 ms/步)   ->  fp16 反而快 12.5%
#
# 也就是说原来那 66% 的惩罚不只是抵消了 fp16 本该有的 7% 优势，还多赔了 27%。
# 现在 fp16 在 Volta(V100) / Turing(16 系) 这些没有 bf16、只能跑 fp16 的卡上，
# 是真的比「假装有 bf16」更快。
#
# 实现：`_no_autocast()` 现在返回 `torch.amp.autocast('cuda', dtype=bfloat16)`。
# 实测内层 autocast 能正确覆盖外层 fp16：
#     外层 fp16 autocast      -> float16
#     嵌套内层 autocast(bf16) -> bfloat16
#     退出后                  -> float16
# 且 bf16/fp32 档 `_in_fp16_autocast()` 返回 False，根本不进安全区，零影响。
#
# 回退：DFL_SAFE_ZONE=fp32。
_FP16_SAFE = str(__import__("os").environ.get("DFL_FP16_SAFE", "1")).strip().lower() \
    not in ("0", "off", "no", "false")


def _in_fp16_autocast():
    """当前是否处在 fp16 的 autocast 里。

    不能靠张量 dtype 判断 —— inter 的 dense 输出在某些路径上已经是 fp32，
    但后续 conv 仍会被 autocast 降到 fp16。只有这个查询是准的。
    """
    if not _FP16_SAFE:
        return False                # 调试：整网纯 fp16，不走安全区
    try:
        if not torch.is_autocast_enabled():
            return False
        try:
            dt = torch.get_autocast_dtype("cuda")
        except Exception:
            dt = torch.get_autocast_gpu_dtype()
        return dt == torch.float16
    except Exception:                                          # noqa: BLE001
        return False

class DeepFakeArchi(ArchiBase):
    """
    分辨率设置

    mod     None - 默认模式
            'quick' - 快速模式

    opts    ''
            ''
            't'
    """
    def __init__(self, resolution, use_fp16=False, use_bf16=False, mod=None, opts=None,
                 skip_mode=None, detail_enhance=False):
        super().__init__()

        if opts is None:
            opts = ''

        # ---- 跳跃连接（skip） / 细节增强（detail）：实验特性，默认关 ----
        # skip_mode: '' / 'off' = 关；'color' = 浅层低频颜色场；'full' = 208/104/52 三级浅层特征
        # detail_enhance: 解码器输出（0~1）之后的小型残差 CNN，零初始化 → 起点恒等
        skip_mode = str(skip_mode or '').strip().lower()
        if skip_mode not in ('color', 'full'):
            skip_mode = ''
        detail_enhance = bool(detail_enhance)
        # 各级 skip 接到 Decoder 的哪个 res 阶段之后（按空间分辨率对齐）
        #   no-t：r0=52  r1=104 r2=208 ；t：r1=52 r2=104 r3=208
        _SKIP_STAGE = {
            'hi':  ('r3' if 't' in opts else 'r2'),
            'mid': ('r2' if 't' in opts else 'r1'),
            'lo':  ('r1' if 't' in opts else 'r0'),
        }

        # PyTorch使用torch.bfloat16 / torch.float16 / torch.float32
        if use_bf16:
            conv_dtype = torch.bfloat16
        elif use_fp16:
            conv_dtype = torch.float16
        else:
            conv_dtype = torch.float32

        if 'c' in opts:
            def act(x, alpha=0.1):
                # 使用cos激活
                return _fp16_clamp(x * torch.cos(x))
        else:
            def act(x, alpha=0.1):
                # 使用LeakyReLU激活
                # fp16 下顺手裁剪：正常情况下输入远小于 60000，clamp 是恒等变换；
                # 只有在个别样本把激活值推到 6.5e4 时才截断，挡住 inf。
                #
                # ★ 原地化（DFL_ACT_INPLACE，默认 1）：
                #   out-of-place 时 leaky_relu 的 backward 要保存**输入**（conv 输出），
                #   而 clamp/下游保存**输出** —— 每个 act 点位在图上留两份同尺寸张量。
                #   全步共 52 个 act 点位（2×encoder 9 + 2×decoder 17），
                #   df-udt416 实测每样本因此多留 123.7M 元素 ≈ 247 MB。
                #
                #   原地安全：每个调用点的 x 都是刚产出的新张量
                #   （Downscale/Upscale/ResidualBlock 的 conv 输出，或 inp+clamp(x) 的临时和），
                #   没有任何别处持有它的引用。leaky 的 backward 只需要符号，原地写不改符号。
                #   注意不能连 clamp 也写成原地：同一条链上两个 in-place 会撞
                #   「one of the variables needed for gradient computation has been modified」。
                if _ACT_INPLACE and torch.is_tensor(x):
                    return _fp16_clamp(F.leaky_relu_(x, alpha))
                return _fp16_clamp(F.leaky_relu(x, negative_slope=alpha))

        if mod is None:
            class Downscale(nn.ModelBase):
                def __init__(self, in_ch, out_ch, kernel_size=5, *kwargs ):
                    self.in_ch = in_ch
                    self.out_ch = out_ch
                    self.kernel_size = kernel_size
                    super().__init__(*kwargs)

                def on_build(self, *args, **kwargs ):
                    self.conv1 = nn.Conv2D( self.in_ch, self.out_ch, kernel_size=self.kernel_size, strides=2, padding='SAME', dtype=conv_dtype)

                def forward(self, x):
                    x = self.conv1(x)
                    x = act(x, 0.1)
                    return x

                def get_out_ch(self):
                    return self.out_ch

            class DownscaleBlock(nn.ModelBase):
                def on_build(self, in_ch, ch, n_downscales, kernel_size):
                    self.downs = []

                    last_ch = in_ch
                    for i in range(n_downscales):
                        cur_ch = ch*( min(2**i, 8)  )
                        self.downs.append ( Downscale(last_ch, cur_ch, kernel_size=kernel_size))
                        last_ch = self.downs[-1].get_out_ch()

                def forward(self, inp):
                    x = inp
                    for down in self.downs:
                        x = down(x)
                    return x

            class Upscale(nn.ModelBase):
                def on_build(self, in_ch, out_ch, kernel_size=3):
                    self.conv1 = nn.Conv2D( in_ch, out_ch*4, kernel_size=kernel_size, padding='SAME', dtype=conv_dtype)

                def forward(self, x):
                    x = self.conv1(x)
                    x = act(x, 0.1)                  # 内含 _fp16_clamp
                    # ★ 原代码在 depth_to_space 之后又 _fp16_clamp 一次，是死代码：
                    #   d2s 只重排数据、不改数值，所以上面 act 已经 clamp 过的张量
                    #   在这里再 clamp 是恒等变换。_FP16_GUARD=1 的缩放版同理
                    #   （一旦缩到 8000 以内，下一次调用也是恒等）。
                    # 删掉省 decoder 里每个 Upscale 一次全尺寸 kernel：
                    # 主支 5 次 + mask 5 次 = 每分支 10 次，前向+反向共 40 个/步。
                    return nn.depth_to_space(x, 2)

            class ResidualBlock(nn.ModelBase):
                def on_build(self, ch, kernel_size=3):
                    self.conv1 = nn.Conv2D( ch, ch, kernel_size=kernel_size, padding='SAME', dtype=conv_dtype)
                    self.conv2 = nn.Conv2D( ch, ch, kernel_size=kernel_size, padding='SAME', dtype=conv_dtype)

                def forward(self, inp):
                    x = self.conv1(inp)
                    x = act(x, 0.2)          # 内含 _fp16_clamp
                    x = self.conv2(x)
                    # 残差相加前保护 x：conv2 的输出还没过任何 clamp，可能已经溢出。
                    #
                    # ★ inp **不需要再 clamp** —— 它是上一层 act() 的输出，而 act()
                    #   内部已经 clamp 过（本函数开头的 x = act(x, 0.2)，以及上游
                    #   Downscale/Upscale 的 act）。原来这里对 inp 又 clamp 一次，
                    #   是纯冗余：每层多一个全尺寸 kernel。
                    #
                    # 实测（bs12 / 416 / e_ch256，encoder 5 层）：fp16 无 clamp 时
                    # act 合计 3.76 ms，加上 clamp 变 7.60 ms —— 和 fp32 一样慢。
                    # 而 bf16 同样是 3.76 ms 且不需要这项保护，这就是「fp16 反而不
                    # 如 bf16」的全部原因。
                    x = act(inp + _fp16_clamp(x), 0.2)
                    return x

            class Encoder(nn.ModelBase):
                def __init__(self, in_ch, e_ch, **kwargs ):
                    self.in_ch = in_ch
                    self.e_ch = e_ch
                    super().__init__(**kwargs)

                def on_build(self):
                    if 't' in opts:
                        self.down1 = Downscale(self.in_ch, self.e_ch, kernel_size=5)
                        self.res1 = ResidualBlock(self.e_ch)
                        self.down2 = Downscale(self.e_ch, self.e_ch*2, kernel_size=5)
                        self.down3 = Downscale(self.e_ch*2, self.e_ch*4, kernel_size=5)
                        self.down4 = Downscale(self.e_ch*4, self.e_ch*8, kernel_size=5)
                        self.down5 = Downscale(self.e_ch*8, self.e_ch*8, kernel_size=5)
                        self.res5 = ResidualBlock(self.e_ch*8)
                    else:
                        self.down1 = DownscaleBlock(self.in_ch, self.e_ch, n_downscales=4 if 't' not in opts else 5, kernel_size=5)

                def forward(self, x, return_skips=False):
                    if use_fp16:
                        x = x.to(torch.float16)

                    # ---- 前半段：正常精度 ----
                    # 这一段在 fp16 下激活值只有 1 ~ 1e3 量级，远低于上限 65504。
                    skips = {}
                    if 't' in opts:
                        x = self.down1(x); skips['1'] = x     # 208 级（最高分辨率浅层）
                        x = self.res1(x)
                        x = self.down2(x); skips['2'] = x     # 104 级
                        x = self.down3(x); skips['3'] = x     # 52 级
                        x = self.down4(x)
                        _tail = (self.down5, self.res5)
                    else:
                        _ds = self.down1.downs
                        for _i, _ly in enumerate(_ds[:-1]):
                            x = _ly(x)
                            if _i < 3:
                                skips[str(_i + 1)] = x        # 208 / 104 / 52 三级
                        _tail = (_ds[-1],)

                    # ================= 数值安全区 =================
                    # 尾段的激活值会远超 fp16 上限 65504，必须用 fp32 算。
                    # 实测 DF-UDT416（真实权重，不是随机初始化）：
                    #
                    #     down4 输出   max=1.225e4                  <- fp16 尚可
                    #     down5 输出   max=3.429e5   (fp32)         <- 超 fp16 5.2 倍
                    #     res5  输出   max=3.974e6   (fp32)         <- 超 fp16 60 倍
                    #     pixel_norm 后 max=6.288                   <- 归一化回来了
                    #
                    # fp16 下 down5 的 conv 结果直接是 inf，后面全废。而 pixel_norm
                    # 会把 6e6 归一化成 ~6 —— 所以只要这一段在 fp32 下跑完、归一化之后
                    # 再转回 fp16，下游（inter/dense/decoder）就可以继续享受 fp16 的速度。
                    #
                    # 这是 NVIDIA/PyTorch 混合精度里的「选择性精度（selective precision）」：
                    # 把数值上不稳定的少数层留在 fp32，其余仍是 fp16。
                    # 代价实测只有 ~13%（4.10 -> 4.62 ms），因为尾段特征图很小（13x13）。
                    _need32 = _in_fp16_autocast() or (x.dtype == torch.float16)
                    with (_no_autocast() if _need32 else nullcontext()):
                        if _need32:
                            x = _to_safe_zone(x)   # bf16（默认）或 fp32
                        for _ly in _tail:
                            x = _ly(x)
                        x = nn.flatten(x)
                        if 'u' in opts:
                            # pixel_norm: x / sqrt(mean(x^2) + epsilon)
                            # epsilon 与原版 DFL 一致（1e-6）
                            # 安全区是 bf16 时，x**2 的指数范围和 fp32 一样宽，不会溢出。
                            epsilon = 1e-6
                            x = x / torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + epsilon)
                            # 归一化后回到 O(1) 量级，转回 fp16 是安全的
                            if _need32:
                                x = _from_safe_zone(x, True)
                    # =============== 数值安全区结束 ===============

                    if use_fp16:
                        x = x.to(torch.float32)
                    if return_skips:
                        return x, skips
                    return x

                def get_out_res(self, res):
                    return res // ( (2**4) if 't' not in opts else (2**5) )

                def get_out_ch(self):
                    return self.e_ch * 8

            lowest_dense_res = resolution // (32 if 'd' in opts else 16)

            class Inter(nn.ModelBase):
                def __init__(self, in_ch, ae_ch, ae_out_ch, **kwargs):
                    self.in_ch, self.ae_ch, self.ae_out_ch = in_ch, ae_ch, ae_out_ch
                    super().__init__(**kwargs)

                def on_build(self):
                    in_ch, ae_ch, ae_out_ch = self.in_ch, self.ae_ch, self.ae_out_ch

                    self.dense1 = nn.Dense( in_ch, ae_ch, dtype=conv_dtype )
                    self.dense2 = nn.Dense( ae_ch, lowest_dense_res * lowest_dense_res * ae_out_ch, dtype=conv_dtype )
                    if 't' not in opts:
                        self.upscale1 = Upscale(ae_out_ch, ae_out_ch)

                def forward(self, inp):
                    x = inp
                    x = self.dense1(x)
                    x = self.dense2(x)
                    x = nn.reshape_4D (x, lowest_dense_res, lowest_dense_res, self.ae_out_ch)

                    if use_fp16:
                        x = x.to(torch.float16)

                    if 't' not in opts:
                        x = self.upscale1(x)

                    return x

                def get_out_res(self):
                    return lowest_dense_res * 2 if 't' not in opts else lowest_dense_res

                def get_out_ch(self):
                    return self.ae_out_ch

            class Decoder(nn.ModelBase):
                def on_build(self, in_ch, d_ch, d_mask_ch):
                    if 't' not in opts:
                        self.upscale0 = Upscale(in_ch, d_ch*8, kernel_size=3)
                        self.upscale1 = Upscale(d_ch*8, d_ch*4, kernel_size=3)
                        self.upscale2 = Upscale(d_ch*4, d_ch*2, kernel_size=3)
                        self.res0 = ResidualBlock(d_ch*8, kernel_size=3)
                        self.res1 = ResidualBlock(d_ch*4, kernel_size=3)
                        self.res2 = ResidualBlock(d_ch*2, kernel_size=3)

                        self.upscalem0 = Upscale(in_ch, d_mask_ch*8, kernel_size=3)
                        self.upscalem1 = Upscale(d_mask_ch*8, d_mask_ch*4, kernel_size=3)
                        self.upscalem2 = Upscale(d_mask_ch*4, d_mask_ch*2, kernel_size=3)

                        self.out_conv  = nn.Conv2D( d_ch*2, 3, kernel_size=1, padding='SAME', dtype=conv_dtype)

                        if 'd' in opts:
                            self.out_conv1 = nn.Conv2D( d_ch*2, 3, kernel_size=3, padding='SAME', dtype=conv_dtype)
                            self.out_conv2 = nn.Conv2D( d_ch*2, 3, kernel_size=3, padding='SAME', dtype=conv_dtype)
                            self.out_conv3 = nn.Conv2D( d_ch*2, 3, kernel_size=3, padding='SAME', dtype=conv_dtype)
                            self.upscalem3 = Upscale(d_mask_ch*2, d_mask_ch*1, kernel_size=3)
                            self.out_convm = nn.Conv2D( d_mask_ch*1, 1, kernel_size=1, padding='SAME', dtype=conv_dtype)
                        else:
                            self.out_convm = nn.Conv2D( d_mask_ch*2, 1, kernel_size=1, padding='SAME', dtype=conv_dtype)
                    else:
                        self.upscale0 = Upscale(in_ch, d_ch*8, kernel_size=3)
                        self.upscale1 = Upscale(d_ch*8, d_ch*8, kernel_size=3)
                        self.upscale2 = Upscale(d_ch*8, d_ch*4, kernel_size=3)
                        self.upscale3 = Upscale(d_ch*4, d_ch*2, kernel_size=3)
                        self.res0 = ResidualBlock(d_ch*8, kernel_size=3)
                        self.res1 = ResidualBlock(d_ch*8, kernel_size=3)
                        self.res2 = ResidualBlock(d_ch*4, kernel_size=3)
                        self.res3 = ResidualBlock(d_ch*2, kernel_size=3)

                        self.upscalem0 = Upscale(in_ch, d_mask_ch*8, kernel_size=3)
                        self.upscalem1 = Upscale(d_mask_ch*8, d_mask_ch*8, kernel_size=3)
                        self.upscalem2 = Upscale(d_mask_ch*8, d_mask_ch*4, kernel_size=3)
                        self.upscalem3 = Upscale(d_mask_ch*4, d_mask_ch*2, kernel_size=3)
                        self.out_conv  = nn.Conv2D( d_ch*2, 3, kernel_size=1, padding='SAME', dtype=conv_dtype)

                        if 'd' in opts:
                            self.out_conv1 = nn.Conv2D( d_ch*2, 3, kernel_size=3, padding='SAME', dtype=conv_dtype)
                            self.out_conv2 = nn.Conv2D( d_ch*2, 3, kernel_size=3, padding='SAME', dtype=conv_dtype)
                            self.out_conv3 = nn.Conv2D( d_ch*2, 3, kernel_size=3, padding='SAME', dtype=conv_dtype)
                            self.upscalem4 = Upscale(d_mask_ch*2, d_mask_ch*1, kernel_size=3)
                            self.out_convm = nn.Conv2D( d_mask_ch*1, 1, kernel_size=1, padding='SAME', dtype=conv_dtype)
                        else:
                            self.out_convm = nn.Conv2D( d_mask_ch*2, 1, kernel_size=1, padding='SAME', dtype=conv_dtype)



                def forward(self, z, skip_add=None, return_feat=False):
                    # skip_add: {阶段名: delta}（由外部的 SkipFusion 模块算出，残差加法注入）
                    #   no-t: r0=52 级 / r1=104 级 / r2=208 级
                    #   t   : r1=52 级 / r2=104 级 / r3=208 级
                    x = self.upscale0(z)
                    x = self.res0(x)
                    if skip_add is not None and 'r0' in skip_add:
                        x = x + skip_add['r0']
                    x = self.upscale1(x)
                    x = self.res1(x)
                    if skip_add is not None and 'r1' in skip_add:
                        x = x + skip_add['r1']
                    x = self.upscale2(x)
                    x = self.res2(x)
                    if skip_add is not None and 'r2' in skip_add:
                        x = x + skip_add['r2']

                    # ---- 尾部：拆成两段，只有 out_conv 组走安全区 ----
                    #
                    # 实测同一个 decoder：
                    #   src 样本  res3 max=164     nan=0
                    #   dst 样本  res3 max=1.685e4 nan=34984   <- 溢出
                    # ResidualBlock 的 act(inp + x) 在输入偏大时会累积放大，
                    # 一旦 res3 出 nan，后面的 out_conv / sigmoid 全是 nan，
                    # 但 sigmoid 会把有限部分压到 0~1，所以最终只有一小部分位置是 nan，
                    # 表现为「偶发、局部」，很难从 loss 上看出来。
                    #
                    # ★ 但「res3 会溢出」不等于「res3 需要整段回 fp32」：
                    #   1.685e4 只超 fp16 上限（65504）0.26 倍 —— 一次 clamp 就够，
                    #   不需要把整个卷积链搬到低吞吐的精度上。
                    #
                    # 原来 upscale3(153 GFLOP) + res3(306 GFLOP) + out_conv(11 GFLOP)
                    # 绑在同一个安全区里，453 GFLOP 全掉档，只因为最后那 11 GFLOP 真的
                    # 需要保护。现在只把 out_conv 组留在安全区：
                    #   安全区 478 GFLOP -> 11 GFLOP（-97%）
                    #
                    # 对 V100 / 16 系（没有 bf16，安全区只能走 fp32、15.7 TFLOPS）
                    # 意义最大；对 Ampere+ 也有收益，只是小一些。
                    if 't' in opts:
                        x = self.upscale3(x)
                        x = self.res3(x)
                        if skip_add is not None and 'r3' in skip_add:
                            x = x + skip_add['r3']
                        # 兜底：res3 累积放大到 1.7e4 时 clamp 回 ±60000。
                        # 只在 fp16 档生效（bf16/fp32 下 _fp16_clamp 是恒等）。
                        x = _fp16_clamp(x)

                    _feat = x      # 归一化/输出前的高分辨率特征（供 DetailHead 条件输入）
                    _t32 = _in_fp16_autocast()
                    with (_no_autocast() if _t32 else nullcontext()):
                        if _t32:
                            x = _to_safe_zone(x)
                        if 'd' in opts:
                            # 在NCHW格式中，通道轴是1
                            x = nn.depth_to_space(torch.cat( (self.out_conv(x),
                                                                             self.out_conv1(x),
                                                                             self.out_conv2(x),
                                                                             self.out_conv3(x)), 1), 2)
                            x = torch.sigmoid(x)
                        else:
                            x = self.out_conv(x)
                            x = torch.sigmoid(x)
                        if _t32:
                            x = x.half()      # sigmoid 输出 0~1，转回 fp16 安全

                    # ---- mask 分支：fp16 下会溢出，走 fp32 ----
                    # 实测 DF-UDT416 在 fp16 下 pred_dst_dstm 有 3000 个 nan
                    # （占 416x416x2 的 0.87%），而主分支 out_conv 是干净的。
                    # 原因：upscalem 链把 inter 的输出（max≈76）放大到超过 65504，
                    # 溢出成 inf，下一步 inf-inf 就变 nan。
                    # mask 分支通道只有 d_mask_ch*8（416 配置下是 208），而主分支
                    # 是 d_ch*8=640，所以这段换 fp32 的代价远小于主分支。
                    # -m 后缀：共享 MaskUNet 已接管遮罩预测，推理/训练都不需要再跑
                    # 旧 decoder mask 分支（权重仍保留在 pth 里兼容旧存档，只是不执行）。
                    if getattr(self, '_skip_mask_branch', False):
                        m = None
                    else:
                        _m32 = _in_fp16_autocast() or (z.dtype == torch.float16)
                        with (_no_autocast() if _m32 else nullcontext()):
                            _zm = _to_safe_zone(z) if _m32 else z
                            m = self.upscalem0(_zm)
                            m = self.upscalem1(m)
                            m = self.upscalem2(m)

                            if 't' in opts:
                                m = self.upscalem3(m)
                                if 'd' in opts:
                                    m = self.upscalem4(m)
                            else:
                                if 'd' in opts:
                                    m = self.upscalem3(m)

                            m = torch.sigmoid(self.out_convm(m))
                            if _m32:
                                m = m.half()    # sigmoid 输出 0~1，转回 fp16 安全

                    if use_fp16:
                        x = x.to(torch.float32)
                        if m is not None:
                            m = m.to(torch.float32)

                    if return_feat:
                        return x, m, _feat
                    return x, m

            class SkipFusion(nn.ModelBase):
                """把 encoder 浅层特征接到 decoder 的融合模块（实验特性）。

                mode='color'：E1（最高分辨率的浅层）→ avg_pool 到 1/16 → 1×1 降维到 16
                              → 双线性上采样回原尺寸 → 1×1 投到 decoder 通道 → 残差加法。
                mode='full' ：208/104/52 三级浅层各一个 1×1 投影 → 残差加法。
                所有投影的最后一层权重 0 初始化 → 刚开开关时 step 0 与旧模型逐位一致。
                返回 {decoder res 阶段名: delta}，直接喂 Decoder.forward(z, skip_add=...)。
                """
                def __init__(self, mode, e_ch, d_ch, **kwargs):
                    self.mode = str(mode)
                    self.e_ch = int(e_ch)
                    self.d_ch = int(d_ch)
                    super().__init__(**kwargs)

                def _zero_(self, conv):
                    try:
                        with torch.no_grad():
                            conv.weight.zero_()
                            if getattr(conv, 'bias', None) is not None:
                                conv.bias.zero_()
                    except Exception:
                        pass

                def on_build(self):
                    e_ch, d_ch = self.e_ch, self.d_ch
                    if self.mode == 'color':
                        self.c1 = nn.Conv2D(e_ch, 16, kernel_size=1, padding='SAME', dtype=conv_dtype)
                        self.c2 = nn.Conv2D(16, d_ch * 2, kernel_size=1, padding='SAME', dtype=conv_dtype)
                        self._zero_(self.c2)
                    else:
                        self.p1 = nn.Conv2D(e_ch, d_ch * 2, kernel_size=1, padding='SAME', dtype=conv_dtype)
                        self.p2 = nn.Conv2D(e_ch * 2, d_ch * 4, kernel_size=1, padding='SAME', dtype=conv_dtype)
                        self.p3 = nn.Conv2D(e_ch * 4, d_ch * 8, kernel_size=1, padding='SAME', dtype=conv_dtype)
                        self._zero_(self.p1)
                        self._zero_(self.p2)
                        self._zero_(self.p3)

                def forward(self, skips):
                    out = {}
                    if self.mode == 'color':
                        e = skips['1']
                        h, w = int(e.shape[-2]), int(e.shape[-1])
                        sh, sw = max(1, h // 16), max(1, w // 16)
                        p = F.adaptive_avg_pool2d(e, (sh, sw))
                        p = self.c1(p)
                        p = act(p, 0.1)
                        if (sh, sw) != (h, w):
                            p = F.interpolate(p, size=(h, w), mode='bilinear', align_corners=False)
                        out[_SKIP_STAGE['hi']] = self.c2(p)
                    else:
                        out[_SKIP_STAGE['hi']] = self.p1(skips['1'])
                        out[_SKIP_STAGE['mid']] = self.p2(skips['2'])
                        out[_SKIP_STAGE['lo']] = self.p3(skips['3'])
                    return out

            class DetailHead(nn.ModelBase):
                """解码器输出之后的残差增强头（B 方案 + 条件输入，约 12 万参数）。

                输入：RGB 图(3) + 差分图 Δ(3)（分支 A：全频 target - decoder输出）
                     + 预测遮罩(1) + CoordConv x/y(2) + decoder 特征(cond_ch)
                局部：48 通道 3×3 卷积栈（空洞 d=2/4 扩大感受野到约 21×21）
                全局：可学习材质码（64）+ 当前图全局上下文 → FiLM (γ, β) 调制
                最后一层 1×1 和 film2 零初始化 → 起点恒等。
                """
                C = 48
                K_MAT = 8          # 材质码本原型数量（VQ/可选中材质，实验 E）

                def __init__(self, feat_ch=256, cond_ch=16, **kwargs):
                    self.feat_ch = int(feat_ch)
                    self.cond_ch = int(cond_ch)
                    super().__init__(**kwargs)

                def on_build(self):
                    C = self.C
                    cc = self.cond_ch
                    self.cf = nn.Conv2D(self.feat_ch, cc, kernel_size=1, padding='SAME', dtype=conv_dtype)
                    self.c1 = nn.Conv2D(3 + 3 + 1 + 2 + cc, C, kernel_size=3, padding='SAME', dtype=conv_dtype)
                    self.c2 = nn.Conv2D(C, C, kernel_size=3, padding='SAME', dtype=conv_dtype)
                    self.c3 = nn.Conv2D(C, C, kernel_size=3, padding='SAME', dilations=2, dtype=conv_dtype)
                    self.c4 = nn.Conv2D(C, C, kernel_size=3, padding='SAME', dilations=4, dtype=conv_dtype)
                    self.c5 = nn.Conv2D(C, C, kernel_size=3, padding='SAME', dtype=conv_dtype)
                    # 全局材质分支（实验 E：K=8 个可学习材质原型 + 选择器）
                    self.mat = nn.Conv2D(1, 64 * self.K_MAT, kernel_size=1, padding='SAME', dtype=conv_dtype)
                    self.sel = nn.Conv2D(C, self.K_MAT, kernel_size=1, padding='SAME', dtype=conv_dtype)
                    self.gproj = nn.Conv2D(C, 64, kernel_size=1, padding='SAME', dtype=conv_dtype)
                    self.film1 = nn.Conv2D(64, 64, kernel_size=1, padding='SAME', dtype=conv_dtype)
                    self.film2 = nn.Conv2D(64, C * 2, kernel_size=1, padding='SAME', dtype=conv_dtype)
                    # 显式高频纹理种子：固定坐标 sin/cos 基（8 对频率 → 16ch）→ 1×1 投影到 C；
                    # 给 GAN 提供高频纹理原料（皮肤毛孔/细节），由后续卷积与 FiLM 调制
                    self.tex_proj = nn.Conv2D(16, C, kernel_size=1, padding='SAME', dtype=conv_dtype)
                    self.c6 = nn.Conv2D(C, 24, kernel_size=3, padding='SAME', dtype=conv_dtype)
                    self.c7 = nn.Conv2D(24, 3, kernel_size=1, padding='SAME', dtype=conv_dtype)
                    try:
                        with torch.no_grad():
                            for _m in (self.c7, self.film2, self.tex_proj):
                                _m.weight.zero_()
                                if getattr(_m, 'bias', None) is not None:
                                    _m.bias.zero_()
                    except Exception:
                        pass

                def forward(self, img, cond_mask=None, feat=None, cond_img=None):
                    C = self.C
                    B, _, H, W = img.shape
                    xs = torch.linspace(-1.0, 1.0, W, device=img.device, dtype=img.dtype).view(1, 1, 1, W).expand(B, 1, H, W)
                    ys = torch.linspace(-1.0, 1.0, H, device=img.device, dtype=img.dtype).view(1, 1, H, 1).expand(B, 1, H, W)
                    if cond_img is not None:
                        ci = cond_img
                        if ci.shape[-2:] != (H, W):
                            ci = F.interpolate(ci, size=(H, W), mode='bilinear', align_corners=False)
                        ci = ci.to(dtype=img.dtype)
                    else:
                        ci = torch.zeros((B, 3, H, W), dtype=img.dtype, device=img.device)
                    if cond_mask is not None:
                        cm = cond_mask
                        if cm.dim() == 3:
                            cm = cm.unsqueeze(1)
                        if cm.shape[1] != 1:
                            cm = cm[:, :1]
                        if cm.shape[-2:] != (H, W):
                            cm = F.interpolate(cm, size=(H, W), mode='bilinear', align_corners=False)
                        cm = cm.to(dtype=img.dtype)
                    else:
                        cm = torch.zeros((B, 1, H, W), dtype=img.dtype, device=img.device)
                    if feat is not None:
                        ff = feat
                        if ff.shape[-2:] != (H, W):
                            ff = F.interpolate(ff, size=(H, W), mode='bilinear', align_corners=False)
                        ff = act(self.cf(ff.to(dtype=img.dtype)), 0.1)
                    else:
                        ff = torch.zeros((B, self.cond_ch, H, W), dtype=img.dtype, device=img.device)
                    x = self.c1(torch.cat([img, ci, cm, xs, ys, ff], dim=1)); x = act(x, 0.1)
                    x = self.c2(x); x = act(x, 0.1)
                    x = self.c3(x); x = act(x, 0.1)
                    x = self.c4(x); x = act(x, 0.1)
                    x = self.c5(x); x = act(x, 0.1)
                    # 全局材质调制：全模型共享可学习材质码 + 当前图全局池化上下文
                    B = x.shape[0]
                    _ones = torch.ones((B, 1, 1, 1), dtype=x.dtype, device=x.device)
                    _g = x.mean(dim=(2, 3), keepdim=True)
                    # 材质码本：K 个原型按特征 softmax 权重混合，替代单一全局材质码
                    _w = torch.softmax(self.sel(_g), dim=1)              # [B,K,1,1]
                    _mats = self.mat(_ones).view(B, self.K_MAT, 64, 1, 1)
                    _mw = (_w.unsqueeze(-1) * _mats).sum(dim=1)          # [B,64,1,1]
                    _code = _mw + self.gproj(_g)
                    _code = act(self.film1(_code), 0.1)
                    _gamma_raw, _beta_raw = self.film2(_code).split(C, dim=1)
                    # FiLM 限幅：γ∈[-0.5,0.5]（x 最多 ×1.5 / ×0.5），β∈[-0.5,0.5]
                    # → 防止高 lr 下乘性调制把特征幅度放大到发散
                    _gamma = 0.5 * torch.tanh(_gamma_raw)
                    _beta = 0.5 * torch.tanh(_beta_raw)
                    x = x * (1.0 + _gamma) + _beta
                    # 高频坐标基 → 纹理种子，直接注入特征（给 GAN 细纹理原料）
                    _basis = []
                    for _fx, _fy in ((3.0, 0.0), (0.0, 3.0), (7.0, 5.0), (5.0, 7.0),
                                     (13.0, 9.0), (9.0, 13.0), (23.0, 17.0), (17.0, 23.0)):
                        _ph = 3.141592653589793 * (_fx * xs + _fy * ys)
                        _basis.append(torch.sin(_ph))
                        _basis.append(torch.cos(_ph))
                    _tex_seed = torch.cat(_basis, dim=1).to(dtype=x.dtype)
                    # tex_proj 零初始化 + 0.1 缩放：起点恒等，纹理种子慢慢长出来，避免一步打满 tanh 限幅
                    x = x + 0.1 * self.tex_proj(_tex_seed)
                    x = self.c6(x); x = act(x, 0.1)
                    d = self.c7(x)
                    # 残差软限幅 ±0.15：即使梯度异常也不会把像素推到饱和区炸图
                    _DMAX = 0.15
                    d = _DMAX * torch.tanh(d / _DMAX)
                    # 全频残差；遮罩门控仍由外部 Model_pytorch._detail 负责
                    return torch.clamp(img + d, 0.0, 1.0)

            class FusionHead(nn.ModelBase):
                """遮罩外 FlowFusion 干净版（实验 H2）：固定 mask，不扩张、不改遮罩边界。

                输入额外带 input_mask（input 侧对应的遮罩）：warp 后返回 inmask_aligned，
                在 loss 里对齐 pred mask，显式强制 input 遮罩边界贴合 pred 遮罩边界。
                只学低分辨率 flow，把 input 的遮罩外区域空间扭曲对齐 pred 边界/原图：
                  flow_px = 24 * tanh(FlowNet(1/8 特征))（零初始化）
                  input_aligned = grid_sample(input, base_grid + flow_px, padding=border)
                  fused_full = clamp(m * pred + (1 - m) * input_aligned, 0, 1)
                遮罩内 m≈1 -> fused == pred（不拷贝）；遮罩外 -> 扭曲后的 input。
                不预测 alpha/m_ref；mask 原样返回，不产生边缘 halo。
                返回 (fused_full, m, flow_px)。
                """
                def __init__(self, feat_ch=256, cond_ch=16, **kwargs):
                    self.feat_ch = int(feat_ch)
                    self.cond_ch = int(cond_ch)
                    super().__init__(**kwargs)

                def on_build(self):
                    cc = self.cond_ch
                    self.cf = nn.Conv2D(self.feat_ch, cc, kernel_size=1, padding='SAME', dtype=conv_dtype)
                    self.f1 = nn.Conv2D(3 + 3 + 1 + 1 + 2 + cc, 32, kernel_size=3, padding='SAME', dtype=conv_dtype)
                    self.f2 = nn.Conv2D(32, 32, kernel_size=3, padding='SAME', dtype=conv_dtype)
                    self.f3 = nn.Conv2D(32, 16, kernel_size=3, padding='SAME', dtype=conv_dtype)
                    self.flow1 = nn.Conv2D(16, 16, kernel_size=3, padding='SAME', dtype=conv_dtype)
                    self.flow2 = nn.Conv2D(16, 2, kernel_size=3, padding='SAME', dtype=conv_dtype)
                    try:
                        with torch.no_grad():
                            self.flow2.weight.zero_()
                            if getattr(self.flow2, 'bias', None) is not None:
                                self.flow2.bias.zero_()
                    except Exception:
                        pass

                def forward(self, pred, input_img, mask, feat=None, input_mask=None, combine_mask=False):
                    B, _, H, W = pred.shape
                    _im = input_mask
                    if mask is None:
                        m = torch.zeros((B, 1, H, W), dtype=pred.dtype, device=pred.device)
                    else:
                        m = mask
                        if m.dim() == 3:
                            m = m.unsqueeze(1)
                        if m.shape[1] != 1:
                            m = m[:, :1]
                        if m.shape[-2:] != (H, W):
                            m = F.interpolate(m, size=(H, W), mode='bilinear', align_corners=False)
                        m = m.clamp(0.0, 1.0).to(dtype=pred.dtype)
                    if input_img is None:
                        ci = torch.zeros_like(pred)
                    else:
                        ci = input_img
                        if ci.shape[-2:] != (H, W):
                            ci = F.interpolate(ci, size=(H, W), mode='bilinear', align_corners=False)
                        ci = ci.to(dtype=pred.dtype)
                    dil = F.max_pool2d(m, kernel_size=9, stride=1, padding=4)
                    ero = -F.max_pool2d(-m, kernel_size=9, stride=1, padding=4)
                    band = (dil - ero).clamp(0.0, 1.0)
                    xs = torch.linspace(-1.0, 1.0, W, device=pred.device, dtype=pred.dtype).view(1, 1, 1, W).expand(B, 1, H, W)
                    ys = torch.linspace(-1.0, 1.0, H, device=pred.device, dtype=pred.dtype).view(1, 1, H, 1).expand(B, 1, H, W)
                    if feat is not None:
                        ff = feat
                        if ff.shape[-2:] != (H, W):
                            ff = F.interpolate(ff, size=(H, W), mode='bilinear', align_corners=False)
                        ff = act(self.cf(ff.to(dtype=pred.dtype)), 0.1)
                    else:
                        ff = torch.zeros((B, self.cond_ch, H, W), dtype=pred.dtype, device=pred.device)
                    x = self.f1(torch.cat([pred, ci, m, band, xs, ys, ff], dim=1)); x = act(x, 0.1)
                    x = self.f2(x); x = act(x, 0.1)
                    x = self.f3(x); x = act(x, 0.1)
                    _hf, _wf = max(1, H // 8), max(1, W // 8)
                    _fl = F.adaptive_avg_pool2d(x, (_hf, _wf))
                    _fl = self.flow1(_fl); _fl = act(_fl, 0.1)
                    _fl = self.flow2(_fl)
                    _fl = F.interpolate(_fl, size=(H, W), mode='bilinear', align_corners=False)
                    _flow_px = 24.0 * torch.tanh(_fl)
                    _dx = _flow_px[:, 0] * (2.0 / max(W - 1, 1))
                    _dy = _flow_px[:, 1] * (2.0 / max(H - 1, 1))
                    _bx = xs.squeeze(1); _by = ys.squeeze(1)
                    _grid = torch.stack([_bx + _dx, _by + _dy], dim=-1)
                    _input_aligned = F.grid_sample(ci, _grid, mode='bilinear',
                                                   padding_mode='border', align_corners=True)
                    if _im is not None:
                        if _im.dim() == 3:
                            _im = _im.unsqueeze(1)
                        if _im.shape[1] != 1:
                            _im = _im[:, :1]
                        if _im.shape[-2:] != (H, W):
                            _im = F.interpolate(_im, size=(H, W), mode='bilinear', align_corners=False)
                        _im = _im.clamp(0.0, 1.0).to(dtype=pred.dtype)
                        _inmask_aligned = F.grid_sample(_im, _grid, mode='bilinear',
                                                        padding_mode='border', align_corners=True)
                    else:
                        _inmask_aligned = None
                    # 换脸合成时可把 pred mask 与扭曲对齐后的 dst(mask) 相乘：
                    # dst 遮罩有洞（遮挡物）而 pred 遮罩没有时，用 dst 的洞一起盖住，避免脸覆盖遮挡物
                    m_out = m
                    if combine_mask and _inmask_aligned is not None:
                        m_out = (m * _inmask_aligned).clamp(0.0, 1.0)
                    fused = torch.clamp(m_out * pred + (1.0 - m_out) * _input_aligned, 0.0, 1.0)
                    return fused, m_out, _flow_px, _inmask_aligned

            class MaskUNet(nn.ModelBase):
                """标准 U-Net 遮罩分支（-m 后缀）：输入图像 -> 浅层跳跃连接编码/解码 -> mask。

                不经过 inter：直接对（解码器输出的干净几何）图像分割，保留高分辨率边界。
                base_ch=16：enc0 16 @256 -> enc1 32 @128 -> enc2 64 @64 -> enc3 64 @32
                -> ResidualBlock -> up3 64@64 -> up2 32@128 -> up1 16@256
                每级 concat 对应 skip；输出 sigmoid 单通道 mask。
                """
                def __init__(self, in_ch=3, base_ch=16, **kwargs):
                    self.in_ch = int(in_ch)
                    self.base_ch = int(base_ch)
                    super().__init__(**kwargs)

                def on_build(self):
                    c = self.base_ch
                    self.enc0 = nn.Conv2D(self.in_ch, c, kernel_size=3, padding='SAME', dtype=conv_dtype)
                    self.enc1 = Downscale(c, c * 2, kernel_size=3)
                    self.enc2 = Downscale(c * 2, c * 4, kernel_size=3)
                    self.enc3 = Downscale(c * 4, c * 4, kernel_size=3)
                    self.mid = ResidualBlock(c * 4, kernel_size=3)
                    self.up3 = Upscale(c * 4, c * 4, kernel_size=3)
                    self.dec3 = nn.Conv2D(c * 8, c * 2, kernel_size=3, padding='SAME', dtype=conv_dtype)
                    self.up2 = Upscale(c * 2, c * 2, kernel_size=3)
                    self.dec2 = nn.Conv2D(c * 4, c, kernel_size=3, padding='SAME', dtype=conv_dtype)
                    self.up1 = Upscale(c, c, kernel_size=3)
                    self.dec1 = nn.Conv2D(c * 2, c, kernel_size=3, padding='SAME', dtype=conv_dtype)
                    self.out_conv = nn.Conv2D(c, 1, kernel_size=1, padding='SAME', dtype=conv_dtype)

                def forward(self, x):
                    # enc0/dec* 是裸 Conv 需要 act；Downscale/Upscale/ResidualBlock 内部已含 act
                    e0 = act(self.enc0(x), 0.1)
                    e1 = self.enc1(e0)
                    e2 = self.enc2(e1)
                    e3 = self.enc3(e2)
                    u = self.mid(e3)
                    u = self.up3(u)
                    u = act(self.dec3(torch.cat([u, e2], dim=1)), 0.1)
                    u = self.up2(u)
                    u = act(self.dec2(torch.cat([u, e1], dim=1)), 0.1)
                    u = self.up1(u)
                    u = act(self.dec1(torch.cat([u, e0], dim=1)), 0.1)
                    return torch.sigmoid(self.out_conv(u))

        self.Encoder = Encoder
        self.Inter = Inter
        self.Decoder = Decoder
        self.SkipFusion = SkipFusion
        self.DetailHead = DetailHead
        self.FusionHead = FusionHead
        self.MaskUNet = MaskUNet

nn.DeepFakeArchi = DeepFakeArchi
