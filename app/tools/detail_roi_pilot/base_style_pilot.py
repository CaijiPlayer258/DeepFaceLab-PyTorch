# -*- coding: utf-8 -*-
"""Quick test: add StyleNoise/FiLM to BaseNet at 64 resolution (same-resolution control)."""
import json, time, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT=Path(r'D:\MyProject\DeepFaceLab-PyTorch-4.1')
sys.path.insert(0, str(ROOT/'app'/'tools'/'detail_roi_pilot'))
from train_eval import ResBlock, coord_grid, DS, psnr, OUT
from train_eval import BaseNet
import cv2

class BaseStyle(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.stem = nn.Conv2d(3+2, c, 3, padding=1)
        self.r1 = ResBlock(c, noise=True, film_dim=c)
        self.r2 = ResBlock(c, noise=True, film_dim=c)
        self.r3 = ResBlock(c, noise=False)
        self.out = nn.Conv2d(c,3,3,padding=1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
    def forward(self,x):
        xs,ys=coord_grid(*x.shape[-2:], x.device, x.dtype)
        h=torch.cat([x,xs.expand(x.shape[0],-1,-1,-1),ys.expand(x.shape[0],-1,-1,-1)],1)
        h=F.leaky_relu(self.stem(h),0.1)
        ctx=h.mean((2,3))
        h=self.r1(h,ctx,seed=1); h=self.r2(h,ctx,seed=2); h=self.r3(h)
        d=0.15*torch.tanh(self.out(h)/0.15)
        return torch.clamp(x+d,0,1)

def main(steps=6000, batch=16):
    device=torch.device('cuda')
    torch.manual_seed(42); np.random.seed(42)
    tr=DS('train',True); va=DS('val',False)
    G=BaseStyle().to(device); opt=torch.optim.Adam(G.parameters(),lr=2e-4,betas=(0.9,0.99))
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=steps,eta_min=2e-5)
    rng=np.random.default_rng(42); t0=time.time()
    for step in range(1,steps+1):
        idx=rng.integers(0,len(tr),size=batch); arr=[tr[int(i)] for i in idx]
        a=torch.stack([x[0] for x in arr]).to(device); t64=torch.stack([x[1] for x in arr]).to(device)
        y=G(a); loss=F.l1_loss(y,t64)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if step%1000==0: print(step,float(loss),flush=True)
    G.eval(); l1s=[]; ps=[]
    with torch.no_grad():
        for i in range(len(va)):
            x,y64,_=va[i]; y=G(x[None].to(device)).clamp(0,1)
            l1s.append((y-y64[None].to(device)).abs().mean().item()); ps.append(psnr(y,y64[None].to(device)))
    res={'l1':float(np.mean(l1s)),'psnr':float(np.mean(ps)),'sec':time.time()-t0}
    print(res)
    torch.save(G.state_dict(), OUT/'base_style.pt')
    (OUT/'base_style_result.json').write_text(json.dumps(res,indent=2),encoding='utf-8')
if __name__=='__main__': main()
