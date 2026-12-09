import torch
import torch.nn as torch_nn

from core.leras.nn import nn

class LayerBase(torch_nn.Module):
    def __init__(self, name=None, **kwargs):
        super().__init__()
        self.name = name  # 层的名称，用于在ModelBase中注册
        self.build_weights()
    
    #override
    def build_weights(self):
        pass
    
    #override
    def forward(self, *args, **kwargs):
        pass
    
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
    
    def reset_weights(self):
        """就地重新初始化本层权重，返回重建的参数个数。

        ★ 这个方法以前**不存在** —— `LayerBase` 继承的是 `torch_nn.Module`，不是
        `Saveable`。后果：`ModelBase.reset_weights()` 递归调用 `layer.reset_weights()`
        时抛 `AttributeError`，被 `except Exception: pass` 吞掉，于是整个模型的
        `reset_weights()` 恒返回 0。

        而 `module_loader._reset_module_weights()` 在拿到 0 时会走兜底
        `w.normal_(0.0, 0.02)` —— 把所有 kernel 硬洗成 std=0.02。对 `use_wscale` 的层
        这是灾难：forward 里还要再乘一次 wscale（0.02~0.1），逐层衰减后判别器输出与
        输入 bit 级无关，`dz` 精确为 0，`d_gan` 永远停在 2·ln2 = 1.386 —— 看上去像
        「判别器在纳什平衡」，实际是死的，而且会一直往「常数输出 0」这个 BCE 全局最优
        收敛（实测 dz 2.9e-11 → 1.9e-12，是变坏不是自愈）。

        实测指纹：`_sp16_SAEHD_GAN.pth` 里每个 3×3 kernel 的 std 恰好 0.0200。

        做法必须**就地**：`build_weights()` 新建 Parameter 对象，而优化器持有旧对象的
        引用；直接换对象等于让优化器对着已不在网络里的张量更新，梯度写不回模型。
        所以：记旧对象 → build_weights() 拿新数值 → copy 回旧对象 → 属性指回旧对象。
        """
        build = getattr(self, 'build_weights', None)
        if not callable(build):
            return 0
        params = [(a, p) for a, p in list(getattr(self, '_parameters', {}).items())
                  if isinstance(p, torch_nn.Parameter)]
        buffers = [(a, b) for a, b in list(getattr(self, '_buffers', {}).items())
                   if isinstance(b, torch.Tensor)]
        if not params and not buffers:
            return 0
        backup = {}
        with torch.no_grad():
            for a, p in params:
                backup[a] = p.detach().clone()
        try:
            build()
        except Exception:
            return 0
        n = 0
        try:
            with torch.no_grad():
                for attr, old in params:
                    new = self._parameters.get(attr)
                    if isinstance(new, torch_nn.Parameter) and new is not old \
                            and tuple(new.shape) == tuple(old.shape):
                        old.data.copy_(new.data)
                    self._parameters[attr] = old      # 恢复旧对象，优化器引用不失效
                    n += 1
                for attr, old in buffers:
                    new = self._buffers.get(attr)
                    if isinstance(new, torch.Tensor) and new is not old \
                            and tuple(new.shape) == tuple(old.shape):
                        old.data.copy_(new.data)
                    self._buffers[attr] = old
        except Exception:
            try:
                with torch.no_grad():
                    for attr, val in backup.items():
                        p = self._parameters.get(attr)
                        if p is not None and tuple(p.shape) == tuple(val.shape):
                            p.data.copy_(val)
            except Exception:
                pass
            return 0
        return n
    def get_weights(self):
        return list(self.parameters())
    
    def get_weights_np(self):
        return [w.detach().cpu().numpy() for w in self.get_weights()]
    
    def set_weights(self, new_weights):
        weights = self.get_weights()
        if len(weights) != len(new_weights):
            raise ValueError('len of lists mismatch')
        
        for w, new_w in zip(weights, new_weights):
            if isinstance(new_w, (torch_nn.Parameter, torch.Tensor)):
                src = new_w.data if hasattr(new_w, 'data') else new_w
                w.data.copy_(src.to(device=w.device, dtype=w.dtype))
            else:
                import numpy as np
                if isinstance(new_w, np.ndarray):
                    src = torch.from_numpy(new_w).reshape(w.shape)
                else:
                    src = torch.tensor(new_w).reshape(w.shape)
                w.data.copy_(src.to(device=w.device, dtype=w.dtype))


nn.LayerBase = LayerBase
