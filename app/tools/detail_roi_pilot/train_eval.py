# -*- coding: utf-8 -*-
"""Standalone pilot for 256 ROI detail synthesis.

Compares:
  base64   : 64x64 residual CNN -> target64
  roi2x    : 64x64 -> PixelShuffle 2x -> 128x128 -> area downsample -> 64
  roi2x_st : roi2x + StyleNoise (learnable per-block noise) + FiLM style modulation
Trained on 512 aligned ROI crops (target128); target64 from area-downsample.
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

ROOT = Path(r'D:\MyProject\DeepFaceLab-PyTorch-4.1')
DATA = ROOT / 'workspace' / 'experiments' / 'roi_detail' / 'data'
OUT = ROOT / 'workspace' / 'experiments' / 'roi_detail'

def coord_grid(H, W, device, dtype):
    ys = torch.linspace(-1, 1, H, device=device, dtype=dtype).view(1,1,H,1).expand(1,1,H,W)
    xs = torch.linspace(-1, 1, W, device=device, dtype=dtype).view(1,1,1,W).expand(1,1,H,W)
    return xs, ys

class ResBlock(nn.Module):
    def __init__(self, c, noise=False, film_dim=0):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1)
        self.c2 = nn.Conv2d(c, c, 3, padding=1)
        self.noise = noise
        if noise:
            self.noise_strength = nn.Parameter(torch.zeros([]))
            self.register_buffer('const_noise', torch.randn(1, 1, 256, 256) * 0.0, persistent=False)
        if film_dim > 0:
            self.film = nn.Linear(film_dim, c * 2)
            nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)
        else:
            self.film = None
    def forward(self, x, ctx=None, const_noise=False, seed=0):
        y = F.leaky_relu(self.c1(x), 0.1)
        y = self.c2(y)
        if self.noise:
            h, w = y.shape[-2], y.shape[-1]
            if self.training:
                n = torch.randn(y.shape[0], 1, h, w, device=y.device, dtype=y.dtype)
            else:
                # deterministic const noise per spatial size & seed
                g = torch.Generator(device='cpu').manual_seed(1000 + seed * 37 + h * 131)
                n = torch.randn(1, 1, h, w, generator=g).to(device=y.device, dtype=y.dtype)
                if y.shape[0] > 1:
                    n = n.expand(y.shape[0], -1, -1, -1)
            y = y + n * self.noise_strength
        y = F.leaky_relu(x + y, 0.1)
        if self.film is not None and ctx is not None:
            gb = self.film(ctx).unsqueeze(-1).unsqueeze(-1)
            g, b = gb[:, :x.shape[1]], gb[:, x.shape[1]:]
            g = 0.5 * torch.tanh(g); b = 0.5 * torch.tanh(b)
            y = y * (1.0 + g) + b
        return y

class BaseNet(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.stem = nn.Conv2d(3+2, c, 3, padding=1)
        self.r1 = ResBlock(c)
        self.r2 = ResBlock(c)
        self.out = nn.Conv2d(c, 3, 3, padding=1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
    def forward(self, x):
        xs, ys = coord_grid(*x.shape[-2:], x.device, x.dtype)
        h = torch.cat([x, xs.expand(x.shape[0],-1,-1,-1), ys.expand(x.shape[0],-1,-1,-1)], 1)
        h = F.leaky_relu(self.stem(h), 0.1)
        h = self.r1(h); h = self.r2(h)
        d = 0.15 * torch.tanh(self.out(h) / 0.15)
        return torch.clamp(x + d, 0, 1)

class ROINet(nn.Module):
    def __init__(self, c=32, style=False):
        super().__init__()
        self.style = style
        self.stem = nn.Conv2d(3+2, c, 3, padding=1)
        if style:
            self.r1 = ResBlock(c, noise=True, film_dim=c)
            self.r2 = ResBlock(c, noise=True, film_dim=c)
            self.r3 = ResBlock(c, noise=True, film_dim=c)
        else:
            self.r1 = ResBlock(c); self.r2 = ResBlock(c); self.r3 = ResBlock(c)
        self.head = nn.Conv2d(c, 12, 3, padding=1)  # -> PixelShuffle(2) -> 3ch @2x
        self.refine = nn.Conv2d(3, 3, 3, padding=1)
        nn.init.zeros_(self.refine.weight); nn.init.zeros_(self.refine.bias)
    def forward(self, x):
        xs, ys = coord_grid(*x.shape[-2:], x.device, x.dtype)
        h = torch.cat([x, xs.expand(x.shape[0],-1,-1,-1), ys.expand(x.shape[0],-1,-1,-1)], 1)
        h = F.leaky_relu(self.stem(h), 0.1)
        ctx = None
        if self.style:
            ctx = h.mean(dim=(2,3))
        h = self.r1(h, ctx, seed=1)
        h = self.r2(h, ctx, seed=2)
        h = self.r3(h, ctx, seed=3)
        h = self.head(h)
        h = F.pixel_shuffle(h, 2)
        d = 0.15 * torch.tanh(self.refine(h) / 0.15)
        base = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        return torch.clamp(base + d, 0, 1)

class DS(Dataset):
    def __init__(self, split, train=True):
        self.train = train
        self.in64 = np.load(DATA / f'{split}_in64.npy', mmap_mode='r')
        self.tg64 = np.load(DATA / f'{split}_tg64.npy', mmap_mode='r')
        self.tg128 = np.load(DATA / f'{split}_tg128.npy', mmap_mode='r')
        self.n = len(self.in64)
    def __len__(self): return self.n
    def __getitem__(self, i):
        return (torch.from_numpy(self.in64[i].copy()).permute(2,0,1).float()/255.0,
                torch.from_numpy(self.tg64[i].copy()).permute(2,0,1).float()/255.0,
                torch.from_numpy(self.tg128[i].copy()).permute(2,0,1).float()/255.0)

def psnr(a, b):
    mse = F.mse_loss(a, b).item()
    return 99.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)

def eval_model(model, loader, kind, device):
    model.eval()
    l1s, ps = [], []
    with torch.no_grad():
        for a, t64, t128 in loader:
            a = a.to(device); t64 = t64.to(device); t128 = t128.to(device)
            y = model(a)
            if kind == 'base64':
                out64 = y
                l1s.append((out64 - t64).abs().mean().item())
                ps.append(psnr(out64, t64))
            else:
                out64 = F.interpolate(y, size=(64,64), mode='area')
                l1s.append((out64 - t64).abs().mean().item())
                ps.append(psnr(out64, t64))
    return {'l1': float(np.mean(l1s)), 'psnr': float(np.mean(ps))}

def train_one(name, kind, style, train_ds, val_loader, device, steps, batch=16, lr=2e-4, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    if kind == 'base64':
        model = BaseNet().to(device)
    else:
        model = ROINet(style=style).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr*0.1)
    rng = np.random.default_rng(seed)
    model.train()
    t0 = time.time(); last = t0
    for step in range(1, steps+1):
        idx = rng.integers(0, len(train_ds), size=batch)
        a, t64, t128 = [], [], []
        for i in idx:
            x, y64, y128 = train_ds[int(i)]
            a.append(x); t64.append(y64); t128.append(y128)
        a = torch.stack(a).to(device); t64 = torch.stack(t64).to(device); t128 = torch.stack(t128).to(device)
        y = model(a)
        if kind == 'base64':
            loss = F.l1_loss(y, t64)
        else:
            d64 = F.interpolate(y, size=(64,64), mode='area')
            loss = F.l1_loss(y, t128) + F.l1_loss(d64, t64)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if step % 250 == 0 or step == 1:
            ms = (time.time() - last) * 1000.0 / (250 if step > 1 else 1)
            last = time.time()
            print(f'[{name}] step {step}/{steps} loss={loss.item():.4f} {ms:.1f}ms/step', flush=True)
    ev = eval_model(model, val_loader, kind, device)
    print(f'[{name}] eval {ev} total {time.time()-t0:.1f}s', flush=True)
    return model, ev

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--le', type=int, default=1)
    args = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')
    tr = DS('train', True); va = DS('val', False)
    val_loader = torch.utils.data.DataLoader(va, batch_size=32, shuffle=False, num_workers=0)
    results = {'steps': args.steps, 'batch': args.batch, 'train_samples': len(tr), 'val_samples': len(va)}
    models = {}
    for name, kind, style in [('base64','base64',False), ('roi2x','roi2x',False), ('roi2x_style','roi2x',True)]:
        m, ev = train_one(name, kind, style, tr, val_loader, device, args.steps, args.batch)
        results[name] = ev
        models[name] = m
    # speed benchmark 3 ROIs batch1
    bench = {}
    for name, kind, style in [('base64','base64',False), ('roi2x','roi2x',False), ('roi2x_style','roi2x',True)]:
        m = models[name]; m.eval()
        x = torch.rand(1,3,64,64, device=device)
        with torch.no_grad():
            for _ in range(20): m(x)
            torch.cuda.synchronize()
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(100): m(x)
            e1.record(); e1.synchronize()
            ms = e0.elapsed_time(e1)/100.0
        bench[name] = {'ms_per_roi': ms, 'ms_per_face_3rois': ms*3}
    results['speed_3rois'] = bench
    print('speed', bench, flush=True)
    (OUT / 'results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    torch.save({k: v.state_dict() for k, v in models.items()}, OUT / 'pilot_models.pt')

if __name__ == '__main__':
    main()
