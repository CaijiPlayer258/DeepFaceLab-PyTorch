# -*- coding: utf-8 -*-
"""模块加载的统一入口：**加载失败 ⇒ 权重 + 优化器状态一起重置**，并留下结构化事件。

为什么需要这一层
----------------
历史上各调用点都是同一个模式：

    ok = model.load_weights(path)
    if not ok:
        model.init_weights()      # PyTorch 里是 pass —— 也就是"什么都没做"

于是出现两种半重置：
  A. 权重真的被随机初始化了，优化器状态却是从旧存档读进来的（形状还恰好能对上，
     因为文件是按 param_i 顺序存、ms/vs 跟着参数走的）；
  B. 权重文件形状不符（判定失败），优化器文件却加载成功 —— 动量按旧尺度继续推
     新初始化的参数，loss 直接起飞，没有任何提示。

这里把"三件事"绑成一个原子动作：
    1. 权重重置（Saveable.reset_weights，就地重初始化，Parameter 身份不变）
    2. 绑定到这些参数的优化器状态清空（OptimizerBase.reset_state）
    3. 一条结构化事件（load_events.make_event → stdout 前缀 JSON + 进程内缓冲）

并且**反向也管**：优化器自己加载失败（文件缺失/形状不符）照样清状态 + 出事件；
如果某个权重模块已经失败过，与它共享参数的优化器即使文件能读也不加载 ——
否则 A 场景又回来了。
"""
from __future__ import annotations

from core.leras import load_events as _lev
from core.leras import nn
from core.interact import interact as io

# 解码器里“遮罩分支”的层名前缀（decoder 的 upsamplem* / out_convm）。
# 它们和主干同存一个 .pth，所以失败时要能单独把模块名标成 xxx_mask。
MASK_LAYER_PREFIXES = ("upscalem", "out_convm")

_MAX_SHAPES_IN_EVENT = 8


_OPT_CLASS = [None]


def _optimizer_class():
    """拿到 OptimizerBase 类。

    不能只靠 nn.OptimizerBase：那是 Saveable 的注册表，只有当
    core.leras.optimizers.* 被 import 过才存在。少一处 import 就会让
    is_optimizer() 一直返回 False —— 于是"优化器失败也重置状态"整条路静默失效，
    正是这个改动要修的那类 bug，所以这里显式兜住。
    """
    cls = _OPT_CLASS[0]
    if cls is not None:
        return cls
    cls = getattr(nn, 'OptimizerBase', None)
    if cls is None:
        try:
            from core.leras.optimizers.OptimizerBase import OptimizerBase as _OB
            cls = _OB
        except Exception:
            cls = None
    _OPT_CLASS[0] = cls
    return cls


def is_optimizer(obj):
    cls = _optimizer_class()
    if cls is None:
        return False
    try:
        return isinstance(obj, cls)
    except Exception:
        return False


def optimizer_shape_quiet(module, result):
    """优化器状态的「形状不匹配」是否该静音（只记日志，不发横幅事件）。

    典型来源：换优化器（Adam↔AdaBelief↔Lion：动量份数不同）、老模型迁移
    （布局指纹 tag 变了 / param_i 错位）。这些是预期事件，状态重置后照样跑。
    """
    try:
        if not is_optimizer(module):
            return False
        return str(getattr(result, 'reason', '') or '') == _lev.REASON_SHAPE
    except Exception:                                      # noqa: BLE001
        return False


def module_label(module, result=None):
    """事件里显示的模块名。

    普通模块就是自己的 name（encoder / inter_AB / decoder_src …）。
    如果出问题的参数**全部**属于解码器的遮罩分支，就标成 <name>_mask，
    和界面上模块列表的写法一致（decoder_src_mask / decoder_dst_mask）。
    """
    base = getattr(module, 'name', None) or type(module).__name__
    if result is None or not result.affected:
        return base
    owners = [a[0] for a in result.affected if a[0]]
    if owners and all(str(o).lower().startswith(MASK_LAYER_PREFIXES) for o in owners):
        return base + "_mask"
    return base


def optimizer_label(opt):
    return getattr(opt, 'name', None) or type(opt).__name__


def bound_optimizers(module, candidates):
    """返回与 module 的权重**共享参数对象**的优化器（按 Parameter 身份判断）。

    比手工维护 module→optimizer 映射可靠：src_dst_opt 同时管 encoder/inter/decoder，
    code_discriminator 归 D_code_opt，D_src 归 GAN_opt —— 一旦以后拆分/合并优化器，
    手工表就会静默过期（正是"只重置一半"的温床）。
    """
    out = []
    cands = [c for c in (candidates or []) if c is not None]
    if not cands:
        return out
    try:
        ids = set(id(w) for w in module.get_weights())
    except Exception:
        return out
    if not ids:
        return out
    for opt in cands:
        try:
            params = getattr(opt, 'params', None) or []
        except Exception:
            params = []
        if any(id(p) in ids for p in params):
            out.append(opt)
    return out


def _trim_shapes(res):
    """事件里只带少量形状：大模型的 expected_shapes 动辄几百项，整条 JSON 会爆。"""
    exp, fnd = res.expected_shapes, res.found_shapes
    total = max(len(exp), len(fnd))
    if total <= _MAX_SHAPES_IN_EVENT:
        return exp, fnd, total, False
    keep = [a[1] for a in res.affected[:_MAX_SHAPES_IN_EVENT]] or list(range(min(4, total)))
    sel = sorted(set(keep))
    return ([exp[i] for i in sel if i < len(exp)],
            [fnd[i] for i in sel if i < len(fnd)], total, True)


def _has_wscale_layers(module) -> bool:
    """模块里有没有判别器那样的 3x3 卷积层 —— 有才做尺度校验。

    ★ 2026-12：判别器的 `use_wscale` 已经**全部去掉**（见 PatchDiscriminator.py）。
    原因：TF 版 `Conv2D` 的 `use_wscale` 默认是 False，iperov 建判别器时一个都不传，
    走的是 glorot_uniform。我们这边每一层都传了 True —— 两者不是同一个网络。

    wscale 的真正后果不是「初始化不同」这么轻：参数里存 normal_(std=1)，forward 乘
    wscale = gain/sqrt(fan_in)，于是 dL/dW_raw = wscale * dL/dW_eff。Adam/AdaBelief
    的 m/sqrt(v) 对梯度**尺度**近似不变，所以有效步长 ≈ lr * wscale。实测各层 wscale
    差 28 倍（in_conv 0.577 vs convs[4] 0.021）—— 判别器顶层学得飞快、底层几乎不动，
    而生成器（AE 那些 conv 没有 wscale）是全层统一速度。

    所以现在判据也换了：不再看「std 是否在 [0.5,2.0]」（那是 wscale 存 normal_(std=1)
    时才能用的），改成看「各层 std 是否被洗成了同一个值」。
    """
    for lay in (getattr(module, 'layers', None) or []):
        if int(getattr(lay, 'kernel_size', 0) or 0) == 3:
            return True
        if _has_wscale_layers(lay):
            return True
    return False


def _is_discriminator_module(module) -> bool:
    """只有判别器才做「std 被洗成常数」的尺度校验。

    那段校验是给 GAN 判别器写的（docs/56）。它原来用「有没有 3x3 卷积」来选模块 ——
    可 encoder / decoder 也全是 3x3 卷积，于是一个**训练好的真模型**（DF-UDT416 的
    TF .npy）也会被扫：encoder 4 层 3x3 的 std 最小 0.0882、最大/最小 < 2.0 →
    被判「已损坏」、reset 成随机 —— 转换出来的 encoder 直接是废的。
    （8091b2f 补了 io import 之后这校验才真正开始跑，所以是那之后才炸出来的。）
    """
    cls = type(module).__name__.lower()
    if 'discriminator' in cls:
        return True
    nm = str(getattr(module, 'name', '') or '')
    return nm in ('D_src', 'D_src_dst', 'D_code', 'dis', 'GAN')


def check_weight_scale(module, ratio_floor: float = 1.35) -> dict:
    """检查判别器各层 3x3 kernel 的 std 分布是否还被洗成了同一个值。

    为什么需要：判别器权重曾被兜底洗成 `normal_(0, 0.02)`（docs/56 记过），
    形状完全正常、加载 ok=True，但输出与输入 bit 级无关，`dz` 精确为 0，
    `d_gan` 永远是 2·ln2 —— 看起来像「判别器在纳什平衡」，实际是死的。
    而且实测是**单向锁死**：从塌缩态再跑 150 步，dzmax 只从 4.2e-15 挪到 2.2e-11。

    ★ 判据（2026-12 换过）：`use_wscale` 去掉之后，健康权重的 std 会随 fan_in 变化
    （实测 0.0755 / 0.0475 / 0.0389 / 0.0341 / 0.0282，比值 2.7），而被洗成常数
    0.02 的那种，各层 std 几乎完全相同、比值趋近 1。所以判 max/min。

    1x1 卷积（in_conv / out_conv / center_*）的 fan_in 很小，std 天然离群，不参与。
    """
    info = {'checked': 0, 'bad': 0, 'worst_std': None, 'worst_name': '',
            'ratio': None}
    try:
        import torch
    except Exception:
        return info
    layers = getattr(module, 'layers', None)
    todo = list(layers) if isinstance(layers, (list, tuple)) else []
    if not todo:
        todo = [module]

    def _collect(items, stds, names):
        for lay in items:
            sub = getattr(lay, 'layers', None)
            if isinstance(sub, (list, tuple)) and sub:
                _collect(sub, stds, names)
                continue
            if int(getattr(lay, 'kernel_size', 0) or 0) != 3:
                continue
            w = getattr(lay, 'weight', None)
            if w is None or not hasattr(w, 'std'):
                continue
            try:
                stds.append(float(w.detach().float().std()))
                names.append(getattr(lay, 'name', None) or type(lay).__name__)
            except Exception:                              # noqa: BLE001
                continue

    stds, names = [], []
    _collect(todo, stds, names)
    info['checked'] = len(stds)
    if len(stds) < 3:
        return info

    lo = min(stds)
    hi = max(stds)
    info['worst_std'] = lo
    info['worst_name'] = names[stds.index(lo)]
    ratio = (hi / lo) if lo > 1e-12 else 0.0
    info['ratio'] = ratio

    # 被洗成同一个常数时 ratio ≈ 1；健康权重随 fan_in 变化。
    # 实测：修正后的好档 ratio=4.13，被洗成 N(0,0.02) 的 _sp16 ratio=1.017。
    # ★ 阈值 2.0 会把健康的 D_src (patch16/dims16) 误判：它 6 层 3x3 的 std
    #   范围实测 max/min = 1.95（正好 < 2.0）→ 被判损坏 reset，还留下 corrupt
    #   加载事件，导致之后每次 save() 都被闸门挡住（训练白跑几万步）。
    #   改 1.35：远离「常数 1.02」，又给健康权重留足余量。
    # 另外单独兜一个「全部塌到接近 0」的情况。
    if hi < 1e-3 or ratio < float(ratio_floor):
        info['bad'] = len(stds)
    return info

def _reset_module_weights(module):
    """把模块权重重新初始化（就地，保持 Parameter 身份）。

    ★ 兜底那一支曾经是 `w.normal_(0.0, 0.02)` —— 硬编码 std=0.02。这是错的，而且
    会造成一个非常隐蔽的故障，实测过：

      · `UNetPatchDiscriminator` 的 `convs` / `upconvs` 是 **plain Python list**
        （见 PatchDiscriminator.py 的注释），它们的 `weight` 不在 `_parameters` 里，
        所以 `Saveable._reset_leaf_weights()` 里 `if not params and not buffers: return 0`
        会直接放弃 —— `reset_weights()` 返回 0。
      · 于是每次「文件不存在 → 重置」都落进这个兜底，把 16 个 conv kernel 全洗成
        std=0.02。而 `Conv2D.forward` 里 `weight = weight * self.wscale`（use_wscale）
        还要再乘一次 0.02~0.1 → 有效 std 掉到 ~0.0004。
      · 8 层 LeakyReLU 累积衰减后，判别器输出与输入**完全无关**：
        `dz = |D(x1)-D(x2)|` 精确为 0.00000，`d_gan` 永远等于 2·ln2 = 1.386，
        看上去像「判别器在纳什平衡」，实际是「权重被洗成了一堆接近 0 的噪声」。
      · 实测数字：`|w| = 62.42`，而正确的 fresh init 是 `|w| = 3113.2`，比值恰好 1/50。

    正确做法是让每层用它**自己的**初始化器重建（`build_weights()` 里对 use_wscale
    模块用 normal_(std=1)，对其余用 xavier_uniform_ / 各自的 kernel_initializer）。
    按层下放到 `LayerBase` 去调，而不是在 ModelBase 层面对 `get_weights()` 一刀切。
    """
    n = 0
    try:
        n = int(module.reset_weights() or 0)
    except Exception:
        n = 0
    if n == 0:
        # 兜底：逐层调各自的 build_weights()，保住 use_wscale 的 std=1 / xavier 的分布差异
        n = _rebuild_by_layers(module)
    if n == 0:
        # 最后一层兜底（模块既没有 layers 也没有 build_weights）：只能洗随机。
        # 这里仍然要避开硬编码 0.02 —— 用 1/sqrt(fan_in) 量级会差 100 倍。
        # 取 std=1.0：对有 use_wscale 的层是正确的（它们期望 std=1，前向再乘 wscale）；
        # 对没有 wscale 的层偏大，但比 0.02 那种缩小 50 倍安全得多（大不了梯度大一点，
        # 有 clipnorm 兜着，而且不会把网络变成常数函数）。
        try:
            import torch
            with torch.no_grad():
                for w in module.get_weights():
                    if w.is_floating_point():
                        w.normal_(0.0, 1.0)
                        n += 1
        except Exception:
            pass
    return n


def _rebuild_by_layers(module) -> int:
    """逐层调 build_weights() 重建，返回重建的参数个数。

    为什么要逐层：`get_weights()` 拿到的是**扁平张量列表**，没法知道哪个张量该用
    哪种初始化；而每个 LayerBase 自己知道（use_wscale → normal_(std=1)，
    否则 → kernel_initializer / xavier_uniform_）。
    """
    n = 0
    layers = getattr(module, 'layers', None)
    if isinstance(layers, (list, tuple)) and layers:
        for layer in layers:
            try:
                n += _rebuild_by_layers(layer)
            except Exception:                           # noqa: BLE001
                pass
        return n
    build = getattr(module, 'build_weights', None)
    if not callable(build):
        return 0
    # 记下重建前的张量对象，build_weights() 之后把数值搬回去、再把属性指回旧对象，
    # 这样优化器持有的引用不会失效。
    olds = []
    for attr, p in list(getattr(module, '_parameters', {}).items()):
        try:
            import torch as _t
            if isinstance(p, _t.nn.Parameter):
                olds.append((attr, p))
        except Exception:                               # noqa: BLE001
            pass
    # 关键：即使 _parameters 为空也要调 build_weights() —— 有些层（以及
    # PatchDiscriminator 里那些 plain list 里的 Conv2D）走的不是标准注册路径。
    try:
        build()
    except Exception:                                   # noqa: BLE001
        return 0
    params = getattr(module, '_parameters', {}) or {}
    for attr, old in olds:
        new = params.get(attr)
        try:
            import torch as _t
            if isinstance(new, _t.nn.Parameter) and new is not old:
                if tuple(new.shape) == tuple(old.shape):
                    old.data.copy_(new.data)
        except Exception:                               # noqa: BLE001
            pass
        params[attr] = old
    # 数一下这个层重建了多少个张量（_parameters 空时用 get_weights 的长度兜底）
    cnt = len(olds)
    if cnt == 0:
        try:
            gw = getattr(module, 'get_weights', None)
            if callable(gw):
                cnt = len(gw())
        except Exception:                               # noqa: BLE001
            cnt = 0
    return cnt


def reset_optimizers(optimizers, emit=False):
    """清空一批优化器的状态，返回被清空的优化器名。"""
    names = []
    for opt in (optimizers or []):
        if opt is None:
            continue
        try:
            opt.reset_state()
            names.append(optimizer_label(opt))
        except Exception:
            pass
    return names


def load_or_init_phase(entries, path_of, do_init_of=None, optimizers=(),
                       iter_=0, model_prefix=None, emit=True, stream=None):
    """按顺序加载一组 (module, filename)：**失败即重置权重 + 清优化器状态 + 出事件**。

    这是 Model_SAEHD 加载循环里唯一有语义的一段，抽出来是为了能被测试直接驱动
    （测试跑的就是训练时跑的那份代码，不是复刻一份）。

    entries     [(module, filename), ...]，顺序即加载顺序（优化器通常排在最后）
    path_of     filename -> 绝对路径
    do_init_of  (module, filename) -> True 表示"这次不读存档，直接初始化"
                （首次运行 / 刚关掉预训练 / GAN 换模型 等模型侧判断）
    返回        [{'module','filename','ok','skipped','event','needs_init'}, ...]
    """
    results = []
    blocked_opt_ids = set()   # 参数被重置过的模块所绑定的优化器：存档不能再读
    for module, filename in entries:
        skip = False
        if do_init_of is not None:
            try:
                skip = bool(do_init_of(module, filename))
            except Exception:
                skip = False
        ok = False
        event = None
        if not skip:
            path = path_of(filename)
            if is_optimizer(module) and id(module) in blocked_opt_ids:
                # 它的参数刚被重新初始化：存档哪怕结构完好也不能读，
                # 否则动量按旧轨迹推新权重（就是"只重置一半"那个 bug）。
                try:
                    module.reset_state()
                except Exception:
                    pass
                ok = False
                # 不额外发事件：模块那一条已经写了 optimizers_reset
            else:
                opts = (() if is_optimizer(module)
                        else bound_optimizers(module, optimizers))
                ok, event = load_or_reset(module, path, optimizers=opts,
                                          model_prefix=model_prefix, iter_=iter_,
                                          emit=emit, stream=stream)
                if not ok and opts:
                    for o in opts:
                        blocked_opt_ids.add(id(o))
        results.append({'module': module, 'filename': filename, 'ok': ok,
                        'skipped': skip, 'event': event,
                        'needs_init': (not ok)})
    return results


def load_or_reset(module, filename, optimizers=(), model_prefix=None,
                  iter_=0, emit=True, stream=None):
    """加载一个模块；失败则**权重重置 + 优化器状态清空 + 结构化事件**。

    返回 (ok, event)。event 只在失败时非 None。
    """
    if is_optimizer(module):
        return _load_optimizer(module, filename, iter_=iter_, emit=emit, stream=stream)

    try:
        res = module.load_weights_ex(filename, model_prefix=model_prefix)
    except Exception as e:  # 加载器自身炸了也算 corrupt，不再向上抛
        res = _lev.LoadResult(module=getattr(module, 'name', None), path=str(filename),
                              ok=False, reason=_lev.REASON_CORRUPT,
                              detail="加载器异常 %s: %s" % (type(e).__name__, e))

    if res.ok:
        # ★★ 形状全对不等于内容正确。
        #
        #   docs/56 记过这个坑：判别器权重被兜底洗成 N(0, 0.02) 之后形状完全正常，
        #   load_weights_ex 返回 ok=True，于是既不重置也不报警 —— 而 use_wscale 的层
        #   forward 又会再乘一次 wscale，8 层衰减后输出与输入 bit 级无关，dz 精确为 0，
        #   d_gan 永远等于 2*ln2 = 1.386。看起来像「判别器在纳什平衡」，实际是死的。
        #   而且实测是单向锁死：从塌缩态再跑 150 步，dzmax 只从 4.2e-15 挪到 2.2e-11，
        #   训练层面救不回来。所以必须在**加载成功之后**再验一次权重尺度。
        #
        #   只对带 use_wscale 的模块做（判别器）；普通层是 xavier，std 本来就不在
        #   [0.5, 2.0]，一起判会把所有正常权重都判成坏的。
        try:
            _bad = 0
            if _is_discriminator_module(module) and _has_wscale_layers(module):
                _chk = check_weight_scale(module)
                _bad = int(_chk.get('bad') or 0)
                if _bad > 0:
                    io.log_info('[权重] %s 的各层 3x3 kernel std 分布异常：%d/%d 层，最小 %.4f @ %s（比值 %.2f）'
                                % (module_label(module, res), _bad, _chk['checked'],
                                   float(_chk['worst_std'] or 0.0), _chk['worst_name'],
                                   float(_chk.get('ratio') or 0.0)))
                    io.log_info('[权重] 判定为损坏（各层 std 被洗成了同一常数 → 曾被 N(0,0.02) 兜底洗过），重置')
                    res = _lev.LoadResult(module=getattr(module, 'name', None),
                                          path=str(filename), ok=False,
                                          reason=_lev.REASON_CORRUPT,
                                          detail='判别器各层 std 分布异常（比值 %.2f）' % float(_chk.get('ratio') or 0.0))
            if _bad == 0:
                return True, None
        except Exception:                                  # noqa: BLE001
            return True, None

    label = module_label(module, res)
    reset_n = _reset_module_weights(module)
    opt_names = reset_optimizers(optimizers)

    # ★ 「文件不存在」不是故障，是首次训练的正常状态。
    #
    #   典型场景：GAN 判别器（D_src / GAN.pth）只在 gan_power != 0 时才创建，
    #   用户把一个一直 gan_power=0 的模型改成 0.01，第一次训练必然没有 GAN.pth。
    #   以前这里照样发一条 [WARN]「D_src 未能加载（文件不存在），已重置该模块与优化器
    #   状态」，界面上弹红色横幅 —— 看起来像存档坏了，实际什么都没坏。
    #
    #   这里只打一行信息，不进横幅。真正的丢失（用户手动删了文件）在 weights 层面
    #   无法与首次训练区分，但 reset 之后从随机初始化继续本来就是可接受的恢复方式。
    if res.reason == _lev.REASON_MISSING:
        try:
            print("%s：还没有存档，从随机初始化开始（正常）" % label, flush=True)
        except Exception:                                  # noqa: BLE001
            pass
        try:
            module.load_event = None
        except Exception:                                  # noqa: BLE001
            pass
        return False, None

    exp, fnd, total, truncated = _trim_shapes(res)
    res.expected_shapes, res.found_shapes = exp, fnd
    event = _lev.make_event(
        label, res, iter_=iter_, optimizers_reset=opt_names,
        extra={"weights_reset": reset_n,
               "params_total": total,
               "shapes_truncated": truncated,
               "file": res.path})
    if emit:
        _lev.emit_event(event, stream=stream)
        try:
            print(_lev.format_human(event), flush=True)
        except Exception:
            pass
    try:
        module.load_event = event
    except Exception:
        pass
    return False, event


def _load_optimizer(opt, filename, iter_=0, emit=True, stream=None, forced_reason=None,
                    forced_detail="", linked_module=None):
    """优化器自己的加载：失败 → 清状态 + 事件（原因同样分四类）。"""
    if forced_reason is not None:
        res = _lev.LoadResult(module=optimizer_label(opt), path=str(filename),
                              ok=False, reason=forced_reason, detail=forced_detail)
    else:
        try:
            # 优化器状态按形状逐参数存：换过分辨率后只有 Inter 那几个张量对不上，
            # 其余（动量 / 二阶矩 / iterations）都该保留 —— 所以这里一律部分加载。
            res = opt.load_weights_ex(filename, partial=True)
        except Exception as e:
            res = _lev.LoadResult(module=optimizer_label(opt), path=str(filename),
                                  ok=False, reason=_lev.REASON_CORRUPT,
                                  detail="加载器异常 %s: %s" % (type(e).__name__, e))
        if res.ok:
            return True, None

    reset = {}
    try:
        reset = opt.reset_state() or {}
    except Exception:
        pass
    # ★ 暴力覆盖：刚重置出来的新状态**立刻**落盘。
    #
    #   以前只重置内存、等下一个 save 周期去写。问题是提示里已经写着
    #   「已重置该模块状态」，磁盘上却还是那份读不回来的旧文件 ——
    #   没跑到保存点（用户中途停）、或者保存被别的闸门拦住，下次启动就
    #   原样重演一遍：加载失败 → 重置 → 还是那份 → 每次的优化器都是新的。
    #   loss 曲线也就每次从高掉下来一次（动量/二阶矩清零，等效学习率突然变大）。
    #
    #   优化器状态丢了顶多收敛慢一点，不值得为它留一份永远读不回来的文件。
    try:
        opt.save_weights(filename)
        print("[!] %s: 磁盘上那份读不回来，已用新状态覆盖（下次启动不会再报）"
              % optimizer_label(opt), flush=True)
    except Exception as _e:                                  # noqa: BLE001
        print("[!] %s: 覆盖旧状态失败（%s: %s）—— 下次启动仍会重复这条"
              % (optimizer_label(opt), type(_e).__name__, str(_e)[:120]), flush=True)
    # 同理：优化器状态文件不存在 = 这个优化器第一次建（比如刚打开 GAN 时的 GAN_opt），
    # 不是故障。以前和「文件损坏」一样发 WARN，用户会以为存档毁了。
    if res.reason == _lev.REASON_MISSING:
        try:
            print("%s：还没有存档，从零状态开始（正常）" % optimizer_label(opt), flush=True)
        except Exception:                                  # noqa: BLE001
            pass
        return False, None

    # ★ 优化器状态的「形状不匹配」是预期事件，不弹横幅。
    #
    #   两个常见场景必然对不上：
    #     · 老模型迁移过来 —— 优化器状态的张量布局换过代（后来加了 lr_cur / 调度器
    #       状态），旧文件的 param_i 整体错位；
    #     · 换优化器（Adam ↔ AdaBelief ↔ Lion）—— 动量/二阶矩的份数都不一样。
    #   这两种情况上面已经 reset_state() 并把新状态覆盖落盘了，状态本身没坏。
    #   以前照样发结构化事件 → 界面弹一条「src_dst_opt 未能加载（形状不匹配）」，
    #   每次迁移/换优化器都来一遍，用户以为是存档出事。这里降成一行普通日志。
    #   真正的内容损坏（REASON_CORRUPT）仍照旧发事件。
    if res.reason == _lev.REASON_SHAPE:
        try:
            print("[i] %s：状态与当前优化器/参数布局不一致（换过优化器或老模型迁移属正常），"
                  "已清空并从零状态开始" % optimizer_label(opt), flush=True)
        except Exception:                                  # noqa: BLE001
            pass
        return False, None

    exp, fnd, total, truncated = _trim_shapes(res)
    res.expected_shapes, res.found_shapes = exp, fnd
    event = _lev.make_event(
        optimizer_label(opt), res, iter_=iter_,
        optimizers_reset=[optimizer_label(opt)],
        extra={"weights_reset": 0,
               "params_total": total,
               "shapes_truncated": truncated,
               "file": res.path,
               "linked_module": linked_module,
               "state_cleared": bool(reset.get("params", 0) or reset.get("buffers", 0))})
    if emit:
        _lev.emit_event(event, stream=stream)
        try:
            print(_lev.format_human(event), flush=True)
        except Exception:
            pass
    return False, event


def optimizer_blocked_event(opt, filename, failed_module, iter_=0, emit=True, stream=None):
    """某个权重模块已重置 ⇒ 与它共享参数的优化器不再读存档（直接清状态）。"""
    return _load_optimizer(
        opt, filename, iter_=iter_, emit=emit, stream=stream,
        forced_reason=_lev.REASON_SHAPE,
        forced_detail=("参数所属模块 %s 已重置，优化器状态与权重不同步，"
                       "本次不加载存档" % failed_module),
        linked_module=failed_module)
