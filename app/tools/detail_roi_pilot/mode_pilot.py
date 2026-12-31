# -*- coding: utf-8 -*-
"""Alternative route: per-pixel discrete residual mode (bin classification) head.
Proof: for symmetric two-point residual, mean and mode have equal L1 risk, but mode has
nonzero variance/sharpness. Experiment: predict K-bin distribution of residual; argmax mode.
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

class Backbone(nn.Module):
    def __init__(self,c=32):
        super().__init__()
        self.stem=nn.Conv2d(5,c,3,padding=1)
        self.r1=ResBlock(c); self.r2=ResBlock(c); self.r3=ResBlock(c)
    def forward(self,x):
        xs,ys=coord_grid(*x.shape[-2:],x.device,x.dtype)
        h=torch.cat([x,xs.expand(x.shape[0],-1,-1,-1),ys.expand(x.shape[0],-1,-1,-1)],1)
        h=F.leaky_relu(self.stem(h),0.1)
        return self.r3(self.r2(self.r1(h)))

class ModeNet(nn.Module):
    def __init__(self,K=16,R=0.5,c=32):
        super().__init__(); self.K=K; self.R=R
        self.back=Backbone(c)
        self.head=nn.Conv2d(c,3*K,3,padding=1)
        self.register_buffer('centers', torch.linspace(-R,R,K))
    def logits(self,x):
        l=self.head(self.back(x))
        B,_,H,W=l.shape
        return l.view(B,3,self.K,H,W)
    def forward(self,x, mode='argmax'):
        l=self.logits(x)
        p=torch.softmax(l,dim=2)
        if mode=='argmax':
            idx=torch.argmax(l,dim=2,keepdim=True)
            res=torch.gather(p*0 + self.centers.view(1,1,self.K,1,1), 2, idx).squeeze(2)
        else:
            res=(p*self.centers.view(1,1,self.K,1,1)).sum(2)
        return torch.clamp(x+res,0,1), l, res

def sharp(x):
    g=x.mean(1,keepdim=True); k=torch.tensor([[0,1,0],[1,-4,1],[0,1,0]],dtype=x.dtype,device=x.device).view(1,1,3,3)
    return F.conv2d(g,k,padding=1).abs().mean().item()

def main(K=16,R=0.5,steps=5000):
    dev=torch.device('cuda'); torch.manual_seed(42); np.random.seed(42)
    tr=te.DS('train',True); va=te.DS('val',False)
    # residual stats
    rs=[]
    for i in range(0,len(tr),max(1,len(tr)//200)):
        x,y64,_=tr[i]; rs.append((y64-x).reshape(-1).numpy())
    rs=np.concatenate(rs)
    qs={str(q):float(np.quantile(rs,q)) for q in (0.001,0.01,0.05,0.5,0.95,0.99,0.999)}
    print('residual quantiles',qs,'K',K,'R',R,flush=True)
    G=ModeNet(K=K,R=R).to(dev)
    opt=torch.optim.Adam(G.parameters(),lr=2e-4,betas=(0.9,0.99))
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=steps,eta_min=2e-5)
    rng=np.random.default_rng(42); t0=time.time()
    for step in range(1,steps+1):
        idx=rng.integers(0,len(tr),size=16); arr=[tr[int(i)] for i in idx]
        a=torch.stack([x[0] for x in arr]).to(dev); t=torch.stack([x[1] for x in arr]).to(dev)
        l=G.logits(a)
        r=(t-a).clamp(-R,R)
        b=((r+R)/(2*R)*(K-1)).round().long()
        loss=F.cross_entropy(l.reshape(-1,K), b.reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if step%1000==0: print('mode',step,'ce',round(loss.item(),4),flush=True)
    G.eval(); out={}
    for mode in ('argmax','expect'):
        l1s=[];ps=[];sh=[];outs=[]
        with torch.no_grad():
            for i in range(len(va)):
                x,y64,_=va[i]; y,_,_=G(x[None].to(dev), mode=mode); y=y.clamp(0,1)
                l1s.append((y-y64[None].to(dev)).abs().mean().item()); ps.append(psnr(y,y64[None].to(dev))); sh.append(sharp(y))
        out[mode]={'l1':float(np.mean(l1s)),'psnr':float(np.mean(ps)),'sharp':float(np.mean(sh))}
    out['target_sharp']=float(np.mean([sharp(va[i][1][None].to(dev)) for i in range(len(va))]))
    out['sec']=time.time()-t0; out['K']=K; out['R']=R
    print(json.dumps(out,indent=2),flush=True)
    torch.save(G.state_dict(), OUT/f'mode_K{K}.pt')
    (OUT/f'mode_K{K}_results.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    # visual: input, base3(aux_base3.pt), mode argmax, mode expect, target
    from PIL import Image
    base=Backbone() # not exact; load Base3 from real_gan_pilot? use cap_wide48_l1? compare mode vs target only
    sel=[0,1,2,150,151,152]; rows=[]
    with torch.no_grad():
        for i in sel:
            x=va[i][0][None].to(dev)
            imgs=[(va[i][0].permute(1,2,0).numpy()*255).astype(np.uint8)]
            for mode in ('argmax','expect'):
                y,_,_=G(x,mode=mode); imgs.append((y[0].clamp(0,1).cpu().permute(1,2,0).numpy()*255).astype(np.uint8))
            imgs.append(va[i][1].permute(1,2,0).numpy().astype(np.uint8)); rows.append(np.concatenate(imgs,axis=1))
    Image.fromarray(np.concatenate(rows,axis=0)).save(OUT/'mode_compare.png')
    print('saved')
if __name__=='__main__': main()
