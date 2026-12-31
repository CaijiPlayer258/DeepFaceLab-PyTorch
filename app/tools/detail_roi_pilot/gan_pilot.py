# -*- coding: utf-8 -*-
"""Pilot: add small local PatchGAN to base64 / roi2x_style and compare sharpness."""
import json, math, time, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT=Path(r'D:\MyProject\DeepFaceLab-PyTorch-4.1')
sys.path.insert(0, str(ROOT/'app'/'tools'/'detail_roi_pilot'))
from train_eval import BaseNet, ROINet, DS, eval_model, psnr, OUT
import cv2

class PatchD(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 24, 4, 2, 1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(24, 48, 4, 2, 1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(48, 1, 3, 1, 1),
        )
    def forward(self, x): return self.net(x)

def sharp_batch(x):
    # x in [0,1] NCHW -> mean abs Laplacian on gray
    g = x.mean(1, keepdim=True)
    k = torch.tensor([[0,1,0],[1,-4,1],[0,1,0]], dtype=x.dtype, device=x.device).view(1,1,3,3)
    return (F.conv2d(g, k, padding=1).abs()).mean().item()

def run(name, kind, style, steps=3000, batch=16, lr=2e-4, d_lr=1e-4, l1_w=100.0, adv_w=1.0, seed=42):
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(seed); np.random.seed(seed)
    tr=DS('train', True); va=DS('val', False)
    val_loader=torch.utils.data.DataLoader(va, batch_size=32, shuffle=False, num_workers=0)
    G = BaseNet().to(device) if kind=='base64' else ROINet(style=style).to(device)
    D = PatchD().to(device)
    optG=torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5,0.999))
    optD=torch.optim.Adam(D.parameters(), lr=d_lr, betas=(0.5,0.999))
    rng=np.random.default_rng(seed)
    t0=time.time()
    for step in range(1, steps+1):
        idx=rng.integers(0, len(tr), size=batch)
        a=[]; t64=[]; t128=[]
        for i in idx:
            x,y64,y128=tr[int(i)]; a.append(x); t64.append(y64); t128.append(y128)
        a=torch.stack(a).to(device); t64=torch.stack(t64).to(device); t128=torch.stack(t128).to(device)
        # D step
        with torch.no_grad():
            y=G(a); out64=y if kind=='base64' else F.interpolate(y,size=(64,64),mode='area')
        for _ in range(1):
            optD.zero_grad(set_to_none=True)
            real=D(t64); fake=D(out64.detach())
            lossD = 0.5*((real-torch.ones_like(real))**2).mean() + 0.5*((fake-torch.zeros_like(fake))**2).mean()
            lossD.backward(); optD.step()
        # G step
        optG.zero_grad(set_to_none=True)
        y=G(a)
        if kind=='base64':
            out64=y; l1=F.l1_loss(y,t64)
        else:
            out64=F.interpolate(y,size=(64,64),mode='area')
            l1=F.l1_loss(y,t128)+F.l1_loss(out64,t64)
        fake=D(out64)
        adv=((fake-torch.ones_like(fake))**2).mean()
        lossG=l1_w*l1 + adv_w*adv
        lossG.backward(); optG.step()
        if step%500==0 or step==1:
            print(f'[{name}] {step}/{steps} l1={l1.item():.4f} adv={adv.item():.3f} D={lossD.item():.3f}', flush=True)
    # eval
    G.eval(); l1s=[]; ps=[]; sh=[]; sh_t=[]
    with torch.no_grad():
        for i in range(len(va)):
            x,y64,y128=va[i]
            xt=x[None].to(device); y=G(xt)
            out64=y if kind=='base64' else F.interpolate(y,size=(64,64),mode='area')
            out64=out64.clamp(0,1)
            l1s.append((out64-y64[None].to(device)).abs().mean().item())
            ps.append(psnr(out64,y64[None].to(device)))
            sh.append(sharp_batch(out64))
            sh_t.append(sharp_batch(y64[None].to(device)))
    res={'l1':float(np.mean(l1s)),'psnr':float(np.mean(ps)),'sharp':float(np.mean(sh)),'target_sharp':float(np.mean(sh_t)), 'sec':time.time()-t0}
    print(f'[{name}] eval {res}', flush=True)
    torch.save(G.state_dict(), OUT/f'gan_{name}_G.pt')
    return G, res

if __name__=='__main__':
    out={}
    for name,kind,style in [('base64_gan','base64',False), ('roi2x_style_gan','roi2x',True)]:
        G,res=run(name,kind,style,steps=2500)
        out[name]=res
    (OUT/'gan_results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
