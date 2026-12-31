# -*- coding: utf-8 -*-
import json, time, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT=Path(r'D:\MyProject\DeepFaceLab-PyTorch-4.1')
sys.path.insert(0, str(ROOT/'app'/'tools'/'detail_roi_pilot'))
from train_eval import ResBlock, coord_grid, DS, psnr, OUT
class Base3(nn.Module):
    def __init__(self,c=32, style=False):
        super().__init__(); self.style=style
        self.stem=nn.Conv2d(3+2,c,3,padding=1)
        self.r1=ResBlock(c, noise=style, film_dim=(c if style else 0))
        self.r2=ResBlock(c, noise=style, film_dim=(c if style else 0))
        self.r3=ResBlock(c)
        self.out=nn.Conv2d(c,3,3,padding=1); nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
    def forward(self,x):
        xs,ys=coord_grid(*x.shape[-2:],x.device,x.dtype)
        h=torch.cat([x,xs.expand(x.shape[0],-1,-1,-1),ys.expand(x.shape[0],-1,-1,-1)],1)
        h=F.leaky_relu(self.stem(h),0.1); ctx=h.mean((2,3)) if self.style else None
        h=self.r1(h,ctx,seed=1); h=self.r2(h,ctx,seed=2); h=self.r3(h)
        return torch.clamp(x + 0.15*torch.tanh(self.out(h)/0.15),0,1)
def run(style):
    dev=torch.device('cuda'); torch.manual_seed(42); np.random.seed(42)
    tr=DS('train',True); va=DS('val',False); G=Base3(style=style).to(dev)
    opt=torch.optim.Adam(G.parameters(),lr=2e-4,betas=(0.9,0.99)); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=6000,eta_min=2e-5)
    rng=np.random.default_rng(42)
    for step in range(1,6001):
        idx=rng.integers(0,len(tr),size=16); arr=[tr[int(i)] for i in idx]
        a=torch.stack([x[0] for x in arr]).to(dev); t=torch.stack([x[1] for x in arr]).to(dev)
        y=G(a); loss=F.l1_loss(y,t); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    G.eval(); l1s=[]; ps=[]
    with torch.no_grad():
        for i in range(len(va)):
            x,y64,_=va[i]; y=G(x[None].to(dev)).clamp(0,1)
            l1s.append((y-y64[None].to(dev)).abs().mean().item()); ps.append(psnr(y,y64[None].to(dev)))
    return {'l1':float(np.mean(l1s)),'psnr':float(np.mean(ps))}
if __name__=='__main__':
    out={}
    for style in (False, True):
        out['base3_style' if style else 'base3']=run(style)
        print(out, flush=True)
    (OUT/'base3_results.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
