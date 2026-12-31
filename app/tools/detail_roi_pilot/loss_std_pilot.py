# -*- coding: utf-8 -*-
"""Alternative route: training-only local contrast (local std) matching loss.
Proof basis: L1-only optimum is conditional mean; adding a local second-moment target
selects higher-contrast solutions (two-point mode proof). Inference cost unchanged.
"""
import json, time, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT=Path(r'D:\MyProject\DeepFaceLab-PyTorch-4.1')
sys.path.insert(0, str(ROOT/'app'/'tools'/'detail_roi_pilot'))
import train_eval as te
from train_eval import ResBlock, coord_grid, psnr
te.DATA=ROOT/'workspace/experiments/real_roi_detail/data'
OUT=ROOT/'workspace/experiments/real_roi_detail'
class Base3(nn.Module):
    def __init__(self,c=32):
        super().__init__()
        self.stem=nn.Conv2d(5,c,3,padding=1); self.r1=ResBlock(c); self.r2=ResBlock(c); self.r3=ResBlock(c)
        self.out=nn.Conv2d(c,3,3,padding=1); nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
    def forward(self,x):
        xs,ys=coord_grid(*x.shape[-2:],x.device,x.dtype)
        h=torch.cat([x,xs.expand(x.shape[0],-1,-1,-1),ys.expand(x.shape[0],-1,-1,-1)],1)
        h=F.leaky_relu(self.stem(h),0.1); h=self.r3(self.r2(self.r1(h)))
        return torch.clamp(x+0.15*torch.tanh(self.out(h)/0.15),0,1)
def sharp(x):
    g=x.mean(1,keepdim=True); k=torch.tensor([[0,1,0],[1,-4,1],[0,1,0]],dtype=x.dtype,device=x.device).view(1,1,3,3)
    return F.conv2d(g,k,padding=1).abs().mean().item()
def local_std(x,k=5):
    mu=F.avg_pool2d(x,k,1,k//2,count_include_pad=False)
    v=F.avg_pool2d((x-mu).pow(2),k,1,k//2,count_include_pad=False)
    return torch.sqrt(v+1e-6)
def run(name,lam,steps=5000,seed=42):
    dev=torch.device('cuda'); torch.manual_seed(seed); np.random.seed(seed)
    tr=te.DS('train',True); va=te.DS('val',False)
    G=Base3().to(dev); opt=torch.optim.Adam(G.parameters(),lr=2e-4,betas=(0.9,0.99)); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=steps,eta_min=2e-5)
    rng=np.random.default_rng(seed); t0=time.time()
    for step in range(1,steps+1):
        idx=rng.integers(0,len(tr),size=16); arr=[tr[int(i)] for i in idx]
        a=torch.stack([x[0] for x in arr]).to(dev); t=torch.stack([x[1] for x in arr]).to(dev)
        y=G(a); loss=F.l1_loss(y,t)+lam*F.l1_loss(local_std(y),local_std(t))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if step%1000==0: print(name,step,round(loss.item(),4),flush=True)
    G.eval(); l1s=[];ps=[];sh=[]
    with torch.no_grad():
        for i in range(len(va)):
            x,y64,_=va[i]; y=G(x[None].to(dev)).clamp(0,1)
            l1s.append((y-y64[None].to(dev)).abs().mean().item()); ps.append(psnr(y,y64[None].to(dev))); sh.append(sharp(y))
        sht=float(np.mean([sharp(va[i][1][None].to(dev)) for i in range(len(va))]))
    res={'l1':float(np.mean(l1s)),'psnr':float(np.mean(ps)),'sharp':float(np.mean(sh)),'target_sharp':sht,'lam':lam,'sec':time.time()-t0}
    print(name,res,flush=True); torch.save(G.state_dict(),OUT/f'stdloss_{name}.pt')
    return G,res
if __name__=='__main__':
    out={}; models={}
    for name,lam in [('lam025',0.25),('lam05',0.5)]:
        G,res=run(name,lam); out[name]=res; models[name]=G
    (OUT/'stdloss_results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    from PIL import Image
    va=te.DS('val',False); dev=torch.device('cuda'); sel=[0,1,2,150,151,152]; rows=[]
    with torch.no_grad():
        for i in sel:
            x=va[i][0][None].to(dev); imgs=[(va[i][0].permute(1,2,0).numpy()*255).astype(np.uint8)]
            for nm in models: imgs.append((models[nm](x)[0].clamp(0,1).cpu().permute(1,2,0).numpy()*255).astype(np.uint8))
            imgs.append(va[i][1].permute(1,2,0).numpy().astype(np.uint8)); rows.append(np.concatenate(imgs,axis=1))
    Image.fromarray(np.concatenate(rows,axis=0)).save(OUT/'stdloss_compare.png')
    print('saved')
