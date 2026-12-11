import numpy as np
import torch

def get_nn():
    """延迟导入nn以避免循环依赖"""
    from core.leras import nn
    return nn

def get_torch():
    """获取PyTorch模块"""
    return torch

def torch_get_value(tensor):
    t = get_torch()
    if isinstance(tensor, t.Tensor):
        return tensor.detach().cpu().numpy()
    return tensor

def batch_set_value(tuples):
    if len(tuples) != 0:
        for param, value in tuples:
            if isinstance(value, type(param)):
                param.data.copy_(value.data)
            else:
                if isinstance(value, np.ndarray):
                    param.data.copy_(get_torch().from_numpy(value))
                else:
                    param.data.copy_(get_torch().tensor(value))

def init_weights(weights):
    # PyTorch initializes weights when creating the module
    # This function is here for compatibility
    pass

def torch_gradients(loss, vars):
    # PyTorch uses autograd, gradients are computed automatically
    # This is here for compatibility
    return [(None, v) for v in vars]

def average_gv_list(grad_var_list, device_string=None):
    if len(grad_var_list) == 1:
        return grad_var_list[0]
    
    t = get_torch()
    result = []
    for i, (gv) in enumerate(grad_var_list):
        for j,(g,v) in enumerate(gv):
            if g is None:
                continue
            g = g.unsqueeze(0)
            if i == 0:
                result += [ [[g], v]  ]
            else:
                result[j][0] += [g]

    for i,(gs,v) in enumerate(result):
        result[i] = (t.cat(gs, 0).mean(0), v)
    return result

def average_tensor_list(tensors_list, device_string=None):
    if len(tensors_list) == 1:
        return tensors_list[0]
    
    t = get_torch()
    return t.stack(tensors_list, 0).mean(0)

def concat(tensors_list, axis):
    """
    Better version.
    """
    if len(tensors_list) == 1:
        return tensors_list[0]
    return get_torch().cat(tensors_list, axis)

def gelu(x):
    import math
    t = get_torch()
    return x * 0.5 * (1.0 + t.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * t.pow(x, 3))))

def upsample2d(x, size=2):
    t = get_torch()
    import torch.nn.functional as F
    return F.interpolate(x, scale_factor=size, mode='nearest')

def resize2d_bilinear(x, size=2):
    t = get_torch()
    import torch.nn.functional as F
    h = x.shape[2]
    w = x.shape[3]
    
    if size > 0:
        new_size = (h*size, w*size)
    else:
        new_size = (h//-size, w//-size)
    
    return F.interpolate(x, size=new_size, mode='bilinear', align_corners=False)

def resize2d_nearest(x, size=2):
    if size in [-1,0,1]:
        return x
    
    t = get_torch()
    import torch.nn.functional as F
    
    if size > 0:
        raise Exception("")
    else:
        x = x[:,:,::-size,::-size]
    return x

def flatten(x):
    #原版 原版：NHWC→NCHW 后 reshape（通道优先展平），与 DFL 权重布局一致
    return x.reshape(x.size(0), -1)

def max_pool(x, kernel_size=2, strides=2):
    t = get_torch()
    import torch.nn.functional as F
    return F.max_pool2d(x, kernel_size=kernel_size, stride=strides, padding=0)

def reshape_4D(x, w,h,c):
    #原版 原版：展平按 (c,h,w) 通道优先解释（与原版 NCHW 分支一致）
    return x.reshape(-1, c, h, w)

def random_normal(shape, mean=0.0, stddev=1.0, dtype=None):
    t = get_torch()
    if dtype is None:
        dtype = nn.floatx
    return t.randn(shape, dtype=dtype) * stddev + mean

def random_uniform(shape, minval=0.0, maxval=1.0, dtype=None):
    t = get_torch()
    if dtype is None:
        dtype = nn.floatx
    return t.rand(shape, dtype=dtype) * (maxval - minval) + minval

def random_binomial(shape, p=0.0, dtype=None):
    t = get_torch()
    if dtype is None:
        dtype = nn.floatx
    return t.bernoulli(t.full(shape, p, dtype=dtype))

def tf_get_value(tensor):
    return torch_get_value(tensor)

def depth_to_space(x, block_size):
    """
    TF-equivalent depth_to_space for NCHW tensors.

    TF depth_to_space:
      output[n, c, h*r+i, w*r+j] = input[n, (i*r+j)*C_out + c, h, w]
    PT pixel_shuffle:
      output[n, c, h*r+i, w*r+j] = input[n, c*r² + i*r + j, h, w]

    We permute input channels so that pixel_shuffle produces TF-equivalent
    spatial layout — matching what the converted Conv2D weights expect.
    """
    import torch.nn.functional as F
    import torch

    C_in = x.shape[1]
    r = block_size
    C_out = C_in // (r * r)

    if r == 1:
        return x

    # ★ 用 reshape+permute+reshape 一步到位，不要「高级索引 + pixel_shuffle」。
    #
    # 原来的写法是两步全量拷贝：
    #   x[:, perm]            → 一次完整的通道 gather（高级索引，dim=1）
    #   F.pixel_shuffle(...)  → 再拷一遍
    # 而且 perm 每次调用都重建：arange + 4 个整除/取模 + 2 个乘加 = 6~7 个
    # tiny kernel。一步有 18 次调用（2 decoder × 9 次），纯下发开销。
    #
    # 一步版是 view + 一次真实重排；反向也从两次拷贝降到一次。
    # 单次实测（bs2/bf16，现状 → 本实现）：
    #   (2,176,13,13)    241us → 22us
    #   (2,512,26,26)    243us → 26us
    #   (2,1024,26,26)   202us → 24us
    #   (2,256,104,104)  205us → 53us
    # 一个 decoder 的 6 次调用合计 1399us → 227us。
    #
    # 数学等价（TF 的 depth_to_space 通道序），CPU 逐位比对 maxdiff = 0.0。
    B, _, H, W = x.shape
    # ★ 刻意**不**转 channels_last —— 试过，净亏。
    #
    # 动机是：上面这串 permute+reshape 输出恒为 NCHW，而 Upscale 每次 d2s 之后
    # 下游卷积就退回 NCHW 通路（decoder 有 4 次主支 + 5 次 mask 分支的 d2s），
    # 看起来 channels_last 在第一个 d2s 就被中和了。
    #
    # 但实测（bf16 / bs4 / 同进程背靠背）拆开算，转换本身比它换来的收益还贵：
    #
    #   [4,512,52,52]   d2s: NCHW 0.300 → CL 1.317 (+1.017)
    #                   conv: NCHW 3.388 → CL 2.525 (-0.863)   净 -0.154 (亏)
    #   [4,1024,26,26]  d2s: NCHW 0.168 → CL 0.513 (+0.345)
    #                   conv: NCHW 2.688 → CL 2.308 (-0.380)   净 +0.035 (赚)
    #   [4,1024,52,52]  d2s: NCHW 0.667 → CL 2.156 (+1.490)
    #                   conv: NCHW 3.124 → CL 2.466 (-0.658)   净 -0.831 (亏)
    #
    # 原因：从 CL 输入做 reshape+permute+reshape 是真正的跨步转置，代价随 C 线性
    # 增长；而卷积在 CL 下每层只省 20~25%。所以维持 NCHW 输出。
    # 真要拿 NHWC 卷积的收益，得在建图时就把整个 decoder 换成 channels_last 权重
    # 并用 pixel_shuffle 这类原生 NHWC 算子，不是在这个函数里补一次转换。
    return x.reshape(B, r, r, C_out, H, W).permute(0, 3, 4, 1, 5, 2).reshape(B, C_out, H * r, W * r)

def space_to_depth(x, block_size):
    """
    空间到深度的转换
    将NCHW格式的tensor从(N, C, H*r, W*r)转换为(N, C*r^2, H, W)
    其中r是block_size
    """
    t = get_torch()
    import torch.nn.functional as F
    return F.pixel_unshuffle(x, block_size)
def gaussian_blur(x, kernel_size):
    """
    应用高斯模糊（可分离 1D 两遍——数学等价于 2D 高斯卷积，计算量 k²→2k，GPU 更快）
    
    Args:
        x: 输入张量 (N, C, H, W)
        kernel_size: 内核大小
        
    Returns:
        模糊后的张量
    """
    # 兼容：允许传入sigma(float)或kernel_size(int)
    if kernel_size is None:
        return x

    # sigma(float) -> 推导一个合理的kernel_size
    if isinstance(kernel_size, float):
        sigma = max(0.0, float(kernel_size))
        if sigma == 0.0:
            return x
        # 经验：覆盖约3*sigma，两侧各3*sigma
        ks = int(round(sigma * 6.0))
        kernel_size = max(3, ks + (1 - ks % 2))

    if kernel_size <= 0:
        return x
    
    t = get_torch()
    import torch.nn.functional as F
    
    # 确保kernel_size是奇数
    kernel_size = int(kernel_size)
    if kernel_size % 2 == 0:
        kernel_size += 1
    
    # 计算sigma
    sigma = 0.3 * ((kernel_size - 1) * 0.5 - 1) + 0.8
    
    # 创建1D高斯核（可分离）—— 带缓存。
    #
    # 原来每次都现场 arange/exp/sum/repeat×2，约 10 个 tiny kernel。
    # 训练里 masked_training 打开时每步要调 2 次（src/dst 的 mask blur），
    # 纯下发开销 ~0.1 ms/步。同文件 _ssim_map 早就有 _dssim_kernel_cache，这里照抄。
    channels = x.shape[1]
    _gcache = globals().setdefault('_gblur_kernel_cache', {})
    _gkey = (kernel_size, round(sigma, 6), channels, str(x.device), x.dtype)
    _cached = _gcache.get(_gkey)
    if _cached is None:
        coords = t.arange(kernel_size, dtype=x.dtype, device=x.device)
        coords -= kernel_size // 2
        g = t.exp(-(coords ** 2) / (2 * sigma ** 2))
        g /= g.sum()
        # 为每个通道创建1D核（可分离：先列后行，等价于 2D 外积核卷积）
        gv = g.view(1, 1, kernel_size, 1).repeat(channels, 1, 1, 1)  # (C,1,k,1)
        gh = g.view(1, 1, 1, kernel_size).repeat(channels, 1, 1, 1)  # (C,1,1,k)
        _cached = (gv, gh)
        if len(_gcache) > 64:
            _gcache.clear()
        _gcache[_gkey] = _cached
    gv, gh = _cached
    
    # 应用卷积（1D 两遍，SAME padding 与 2D 等价——列核只在 H 维 pad，行核只在 W 维 pad）
    #
    # ★ 竖排那一遍改成「转置 → 横排 → 转回」，绕开 cuDNN 对 (k,1) 核的慢路径
    #   （同 dssim 的 _sep：实测竖排 613~707us vs 横排 92~150us）。
    #   转置与对称 padding 可交换，数学完全等价。
    padding = kernel_size // 2
    blurred = F.conv2d(x.transpose(2, 3), gh, padding=(0, padding), groups=channels).transpose(2, 3)
    blurred = F.conv2d(blurred, gh, padding=(0, padding), groups=channels)
    
    return blurred


def total_variation_mse(x):
    """Total variation loss (MSE form) for NCHW tensor."""
    t = get_torch()
    if x.ndim != 4:
        raise ValueError('total_variation_mse expects NCHW 4D tensor')
    dy = x[:, :, 1:, :] - x[:, :, :-1, :]
    dx = x[:, :, :, 1:] - x[:, :, :, :-1]
    return t.mean(dx * dx) + t.mean(dy * dy)


def style_loss(x, y, gaussian_blur_radius=0, loss_weight=1.0):
    """Simple gram-matrix style loss.

    Args:
        x, y: (N,C,H,W)
        gaussian_blur_radius: int kernel_size or float sigma (passed to gaussian_blur)
        loss_weight: scalar multiplier
    """
    t = get_torch()

    if gaussian_blur_radius not in (None, 0, 0.0):
        x = gaussian_blur(x, gaussian_blur_radius)
        y = gaussian_blur(y, gaussian_blur_radius)

    n, c, h, w = x.shape
    fx = x.view(n, c, h * w)
    fy = y.view(n, c, h * w)

    gx = t.bmm(fx, fx.transpose(1, 2)) / (c * h * w)
    gy = t.bmm(fy, fy.transpose(1, 2)) / (c * h * w)

    return float(loss_weight) * t.mean((gx - gy) ** 2)

def _ssim_map(x, y, max_val=1.0, filter_size=11, k1=0.01, k2=0.03):
    """DSSIM 的逐像素图，**不在空间维降维**。

    DSSIM = (1 - SSIM) / 2

    Returns:
        (N, C, H-fs+1, W-fs+1) 的 dssim 图。原来 dssim() 在这里直接 mean，
        拆出来是为了让 dssim_dual() 能用同一张图取两个不同窗口的平均值。
    """
    t = get_torch()
    import torch.nn.functional as F

    # ★ 必须强制 NCHW 连续布局。
    #
    # 训练路径里 x/y 几乎都是 channels_last（_np_to_torch 转的，.float() 和
    # pred*mask 都会保留该布局）。而下面的 _sep 是 groups=C 的 depthwise conv
    # + NCHW 形状的核 —— cuDNN 对「NHWC 输入 + 小 groups」走慢路径，
    # 实测比 NCHW 慢 2.1~2.9 倍，cudnn.benchmark=True 也救不回来。
    #
    # 转置一次 0.015 ms/张，换来 4 次 dssim 合计 -11.6 ms/步（416/bs2）
    # / -14.0 ms（256/bs12）。输出逐位相同（实测 max|diff| = 0.000e+00）。
    if x.dim() == 4 and not x.is_contiguous():
        x = x.contiguous()
    if y.dim() == 4 and not y.is_contiguous():
        y = y.contiguous()

    # 确保filter_size是奇数
    filter_size = int(filter_size)
    if filter_size % 2 == 0:
        filter_size += 1
    
    # 创建高斯窗口（可分离：1D 两遍，等价于 2D 外积核——VALID 输出形状相同，k²→2k 计算量）
    sigma = 1.5
    channels = x.shape[1]
    # 缓存 1D 核（按 filter_size/sigma/channels/device——省每次生成）
    # cache_key 必须带 dtype —— 下面的核是用 x.dtype 造的（第 305 行 coords）。
    # 漏掉 dtype 的话，先来的 bf16 调用会把 bf16 核塞进缓存，之后 fp32 调用
    # 复用它 → conv2d dtype 不匹配直接 RuntimeError。
    cache_key = (filter_size, sigma, channels, str(x.device), x.dtype)
    _cache = globals().setdefault('_dssim_kernel_cache', {})
    gv_gh = _cache.get(cache_key)
    if gv_gh is None:
        coords = t.arange(filter_size, dtype=x.dtype, device=x.device)
        coords -= filter_size // 2
        g = t.exp(-(coords ** 2) / (2 * sigma ** 2))
        g /= g.sum()
        gv = g.view(1, 1, filter_size, 1).repeat(channels, 1, 1, 1)  # (C,1,k,1)
        gh = g.view(1, 1, 1, filter_size).repeat(channels, 1, 1, 1)  # (C,1,1,k)
        gv_gh = (gv, gh)
        if len(_cache) > 64:
            _cache.clear()
        _cache[cache_key] = gv_gh
    gv, gh = gv_gh
    
    # SSIM常数
    c1 = (k1 * max_val) ** 2
    c2 = (k2 * max_val) ** 2
    
    # 计算均值（padding=VALID，与原版原版 DFL 一致——滤波器不越界，
    # 巨大饱和输入下 SAME 补 0 会扭曲边缘 dssim 数值/梯度导致训练发散）
    # ★ 两遍都走「横排」，竖排那一遍用转置绕开。
    #
    # gv 是 (C,1,k,1)（沿 H 的竖排核），gh 是 (C,1,1,k)（沿 W 的横排核）。
    # 两者计算量完全相同，但 cuDNN 对「NCHW + groups=C + 高瘦核 (k,1)」
    # 会选到一个极差的 kernel —— 实测 k=35 时竖排 613~707us、横排 92~150us，
    # 差 4~7 倍。dssim 每次调用 5 个竖排卷积，每步 4 次 dssim → 20 个，
    # 纯 GPU 时间白烧约 10~12 ms。
    #
    # 转置与 padding 可交换（对称补零），所以数学完全等价：
    # 输出逐位一致（实测 fs35 max|Δ|=0，fs17 4.7e-10 仅累加顺序不同）。
    def _sep(xx):
        v = F.conv2d(xx, gh, padding=0, groups=channels)                                    # 横排：快
        return F.conv2d(v.transpose(2, 3), gh, padding=0, groups=channels).transpose(2, 3)  # 竖排 → 转置成横排
    mu_x = _sep(x)
    mu_y = _sep(y)
    
    mu_x_sq = mu_x ** 2
    mu_y_sq = mu_y ** 2
    mu_xy = mu_x * mu_y
    
    # 计算方差和协方差
    sigma_x_sq = _sep(x ** 2) - mu_x_sq
    sigma_y_sq = _sep(y ** 2) - mu_y_sq
    sigma_xy = _sep(x * y) - mu_xy
    
    # 计算SSIM（数值稳定：巨大饱和输入下分母接近 0 会导致 luminance/cs 巨大 → 梯度爆炸发散）
    eps = 1e-6
    ssim_map = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / \
               ((mu_x_sq + mu_y_sq + c1 + eps) * (sigma_x_sq + sigma_y_sq + c2 + eps))
    ssim_map = ssim_map.clamp(-1.0, 1.0)
    
    # 计算DSSIM（不降维，交给调用方）
    return (1 - ssim_map) / 2


def dssim(x, y, max_val=1.0, filter_size=11, k1=0.01, k2=0.03):
    """结构相似性差异 (DSSIM) 的标量均值，形状 (N, C, 1, 1)。"""
    return _ssim_map(x, y, max_val, filter_size, k1, k2).mean(dim=[2, 3], keepdim=True)


def dssim_dual(x, y, fs_big, fs_small, w_big=5.0, w_small=5.0,
               max_val=1.0, k1=0.01, k2=0.03):
    """两档窗口的 DSSIM 加权和，但**只做一次卷积链**。

    SAEHD 的 loss 原本是 dssim(fs=35)*5 + dssim(fs=17)*5，src/dst 各一组，
    每步 4 条完整 dssim 计算。但 `_ssim_map` 里 sigma 是**硬编码 1.5**，
    filter_size 只改窗口大小 —— 而 sigma=1.5 的高斯权重在 |d|>8 处总和只有 8e-9：

        |d|=5 → 1.0e-3   |d|=7 → 5.0e-6   |d|=8 → 1.8e-7
        |d|=10 → 5.9e-11 |d|=17 → 3.4e-29

    也就是说 fs=35 的 35 个抽头里有 33 个在乘 1e-29~1e-8 的数，
    dssim(35) 与「dssim(17) 的图做中心裁剪后取均值」在数学上几乎同一个量
    （face-like 数据实测相对差 1.85e-5）。所以 5*dssim(35) + 5*dssim(17)
    本质上就是同一个量乘 10，却付了 4 条卷积链的代价。

    这里只算一次 fs_small 的图，再从里面裁出 fs_big 对应的中心区域：
    省掉一半 dssim 调用。实测 loss 段 125.1 → 61.9 ms/步，
    loss 计算图峰值 1458 → 869 MiB，loss 数值相对差 3.3e-5（梯度等价）。
    """
    t = get_torch()
    m = _ssim_map(x, y, max_val, fs_small, k1, k2)
    fs_big = int(fs_big); fs_small = int(fs_small)
    off = (fs_big - fs_small) // 2
    h = x.shape[2] - fs_big + 1
    w = x.shape[3] - fs_big + 1
    if off <= 0 or h <= 0 or w <= 0:
        # 窗口关系不成立（分辨率太小），退回全图均值
        return float(w_big + w_small) * t.mean(m, dim=[2, 3], keepdim=True)
    return (float(w_big) * m[:, :, off:off + h, off:off + w].mean(dim=[2, 3], keepdim=True)
            + float(w_small) * m.mean(dim=[2, 3], keepdim=True))

def _masked_mean_std(x, mask):
    """遮罩加权的逐通道均值/标准差（mask: (N,1,H,W)，与 x:(N,C,H,W) 广播）。"""
    t = get_torch()
    dims = [2, 3]
    wsum = mask.sum(dim=dims, keepdim=True) + 1e-8
    m = (x * mask).sum(dim=dims, keepdim=True) / wsum
    var = ((x - m) ** 2 * mask).sum(dim=dims, keepdim=True) / wsum
    return m, t.sqrt(var + 1e-8)


def color_transfer_torch(alg, img, ref, mask=None):
    """把 img 的**全局色彩**迁移到 ref 的色彩分布上（可微，NCHW）。

    用途：随机偏色训练时，loss 比较的是 CT(pred, C) 与 C，
    于是全局色彩被中性化，模型只需对结构负责 —— 输入色彩异常也不会导致解码异常。

    alg: 'rct' -> 均值/标准差匹配，但**在去相关空间**（Y / R-Y / B-Y）里做。
                  这对应 numpy 侧 Reinhard 用 Lab 的那一层语义：
                  亮度与色度解耦后再各自匹配，不会因为缩放某一通道而扭曲色相/饱和度。
         'mt'  -> 均值/标准差匹配，直接在**原生通道空间**做（遮罩加权）。
                  对应 numpy 侧的 match_tone_np（截图那一版）。
         'lct' -> 逐样本线性最小二乘（img --affine--> ref 的分布）
         其它 / None / 'none' -> 原样返回
    mask: 可选 (N,1,H,W)。给了就**只在该区域内统计**均值/方差。
          全图统计会被背景/头发带偏（脸只占一部分），所以训练时应当传脸部遮罩。
    """
    t = get_torch()
    if alg in (None, '', 'none'):
        return img

    if alg in ('rct', 'mt'):
        dims = [2, 3]
        if alg == 'rct':
            # BGR -> [ Y , R-Y , B-Y ]：一个线性去相关变换（BT.601 亮度权重）。
            # 常数偏移被均值匹配吸收，所以这里不需要 0.5 偏置，也不会引入误差。
            # 在去相关空间里各自匹配 -> 不会因为缩放单通道而改色相/饱和度，
            # 这正是 Reinhard 原论文要求用 Lab 的那个性质（YCbCr 是它的线性近似）。
            ycc = t.tensor([[0.114,  0.587,  0.299],
                            [-0.114, -0.587, 0.701],
                            [0.886, -0.587, -0.299]], device=img.device, dtype=img.dtype)
            ycc_inv = t.linalg.inv(ycc)
            a = t.einsum('ij,njhw->nihw', ycc, img)
            b = t.einsum('ij,njhw->nihw', ycc, ref)
        else:
            a, b = img, ref

        if mask is None:
            m_a = a.mean(dim=dims, keepdim=True)
            s_a = a.std(dim=dims, keepdim=True) + 1e-5
            m_b = b.mean(dim=dims, keepdim=True)
            s_b = b.std(dim=dims, keepdim=True) + 1e-5
        else:
            m_a, s_a = _masked_mean_std(a, mask); s_a = s_a + 1e-5
            m_b, s_b = _masked_mean_std(b, mask); s_b = s_b + 1e-5

        out = (a - m_a) / s_a * s_b + m_b
        if alg == 'rct':
            out = t.einsum('ij,njhw->nihw', ycc_inv, out)
        return out

    if alg == 'lct':
        n, c, hh, ww = img.shape
        x = img.permute(0, 2, 3, 1).reshape(n, -1, c)
        y = ref.permute(0, 2, 3, 1).reshape(n, -1, c)
        xa = t.cat([x, t.ones_like(x[..., :1])], dim=-1)          # (N, HW, C+1)
        xt = xa.transpose(1, 2)                                     # (N, C+1, HW)
        eye = t.eye(xa.shape[-1], device=img.device, dtype=img.dtype) * 1e-4
        if mask is None:
            a_mat = t.matmul(xt, xa) + eye
            b_mat = t.matmul(xt, y)
        else:
            wm = mask.permute(0, 2, 3, 1).reshape(n, -1, 1)         # (N, HW, 1)
            a_mat = t.matmul(xt, xa * wm) + eye
            b_mat = t.matmul(xt, y * wm)
        sol = t.linalg.solve(a_mat, b_mat)                          # (N, C+1, C)
        out = t.matmul(xa, sol).reshape(n, hh, ww, c).permute(0, 3, 1, 2)
        return out

    raise ValueError('unknown color_transfer_torch alg: %r' % (alg,))


def register_ops():
    """注册所有ops函数到nn模块，避免循环依赖"""
    nn = get_nn()
    
    # 基础操作
    nn.torch_get_value = torch_get_value
    nn.batch_set_value = batch_set_value
    nn.init_weights = init_weights
    nn.gradients = torch_gradients
    nn.average_gv_list = average_gv_list
    nn.average_tensor_list = average_tensor_list
    nn.concat = concat
    nn.gelu = gelu
    nn.upsample2d = upsample2d
    nn.resize2d_bilinear = resize2d_bilinear
    nn.resize2d_nearest = resize2d_nearest
    nn.flatten = flatten
    nn.max_pool = max_pool
    nn.reshape_4D = reshape_4D
    nn.random_normal = random_normal
    nn.random_uniform = random_uniform
    nn.random_binomial = random_binomial
    nn.tf_get_value = tf_get_value
    nn.depth_to_space = depth_to_space
    nn.space_to_depth = space_to_depth
    nn.gaussian_blur = gaussian_blur
    nn.dssim = dssim
    nn.dssim_dual = dssim_dual
    nn.total_variation_mse = total_variation_mse
    nn.style_loss = style_loss
    nn.color_transfer_torch = color_transfer_torch
