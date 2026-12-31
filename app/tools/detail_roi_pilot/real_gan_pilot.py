# -*- coding: utf-8 -*-
"""Stronger local PatchGAN pilot on real branch-D pred_pre ROI crops.
Compares Base3 (no style) vs Base3+StyleNoise/FiLM at 64x64 under hinge GAN + R1.
"""
import json, time, sys, math
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT=Path(r'D:\MyProject\DeepFaceLab-PyTorch-4.1')
sys.path.insert(0, str(ROOT/'app'/'tools'/'detail_roi_pilot'))
import train_eval as te
from train_eval import ResBlock, coord_grid, psnr
te.DATA = ROOT/'workspace/experiments/real_roi_detail/data'
OUT = ROOT/'workspace/experiments/real_roi_detail'

class Base3(nn.Module):
    def __init__(self, c=32, style=False):
        super().__init__(); self.style=style
        self.stem=nn.Conv2d(3+2,c,3,padding=1)
        self.r1=ResBlock(c, noise=style, film_dim=(c if style else 0))
        self.r2=ResBlock(c, noise=style, film_dim=(c if style else 0))
        self.r3=ResBlock(c, noise=False, film_dim=(c if style else 0))
        self.out=nn.Conv2d(c,3,3,padding=1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
    def forward(self,x):
        xs,ys=coord_grid(*x.shape[-2:], x.device, x.dtype)
        h=torch.cat([x,xs.expand(x.shape[0],-1,-1,-1),ys.expand(x.shape[0],-1,-1,-1)],1)
        h=F.leaky_relu(self.stem(h),0.1)
        ctx=h.mean((2,3)) if self.style else None
        h=self.r1(h,ctx,seed=1); h=self.r2(h,ctx,seed=2); h=self.r3(h,ctx,seed=3)
        d=0.15*torch.tanh(self.out(h)/0.15)
        return torch.clamp(x+d,0,1)

class PatchD(nn.Module):
    def __init__(self, ch=32):
        super().__init__()
        def sn(c): return nn.utils.spectral_norm(c)
        self.net=nn.Sequential(
            sn(nn.Conv2d(3,ch,4,2,1)), nn.LeakyReLU(0.2, True),
            sn(nn.Conv2d(ch,ch*2,4,2,1)), nn.LeakyReLU(0.2, True),
            sn(nn.Conv2d(ch*2,ch*4,4,2,1)), nn.LeakyReLU(0.2, True),
            sn(nn.Conv2d(ch*4,1,3,1,1)),
        )
    def forward(self,x): return self.net(x)

def sharp(x):
    g=x.mean(1,keepdim=True)
    k=torch.tensor([[0,1,0],[1,-4,1],[0,1,0]],dtype=x.dtype,device=x.device).view(1,1,3,3)
    return F.conv2d(g,k,padding=1).abs().mean().item()

def r1_penalty(D, real):
    real.requires_grad_(True)
    out=D(real)
    g=torch.autograd.grad(outputs=out.sum(), inputs=real, create_graph=True)[0]
    return 0.5*(g.pow(2).flatten(1).sum(1)).mean()

def run(name, style, steps=4000, batch=16, lrG=2e-4, lrD=1e-4, l1w=10.0, advw=0.2, r1w=1.0, seed=42):
    dev=torch.device('cuda')
    torch.manual_seed(seed); np.random.seed(seed)
    tr=te.DS('train', True); va=te.DS('val', False)
    G=Base3(style=style).to(dev); D=PatchD(32).to(dev)
    optG=torch.optim.Adam(G.parameters(), lr=lrG, betas=(0.5,0.999))
    optD=torch.optim.Adam(D.parameters(), lr=lrD, betas=(0.5,0.999))
    rng=np.random.default_rng(seed); t0=time.time()
    for step in range(1, steps+1):
        idx=rng.integers(0,len(tr),size=batch)
        arr=[tr[int(i)] for i in idx]
        a=torch.stack([x[0] for x in arr]).to(dev)
        t=torch.stack([x[1] for x in arr]).to(dev)
        # D step
        with torch.no_grad():
            fake=G(a)
        optD.zero_grad(set_to_none=True)
        real_in=t.detach()
        d_real=D(real_in); d_fake=D(fake.detach())
        lossD = F.relu(1.0-d_real).mean() + F.relu(1.0+d_fake).mean()
        if r1w > 0 and step % 2 == 0:
            lossD = lossD + r1w * r1_penalty(D, t.detach())
        lossD.backward(); optD.step()
        # G step
        D.eval()
        for p in D.parameters(): p.requires_grad_(False)
        optG.zero_grad(set_to_none=True)
        fake=G(a)
        l1=F.l1_loss(fake,t)
        adv=-D(fake).mean()
        lossG=l1w*l1 + advw*adv
        lossG.backward(); optG.step()
        for p in D.parameters(): p.requires_grad_(True)
        D.train()
        if step%500==0 or step==1:
            with torch.no_grad():
                dr=D(t).mean().item(); df=D(fake).mean().item()
            print(f'[{name}] {step}/{steps} l1={l1.item():.4f} adv={adv.item():.3f} D={lossD.item():.3f} dr={dr:.2f} df={df:.2f}', flush=True)
    # eval
    G.eval(); l1s=[]; ps=[]; sh=[]
    with torch.no_grad():
        for i in range(len(va)):
            x,y64,_=va[i]; y=G(x[None].to(dev)).clamp(0,1)
            l1s.append((y-y64[None].to(dev)).abs().mean().item())
            ps.append(psnr(y,y64[None].to(dev))); sh.append(sharp(y))
        sh_t=np.mean([sharp(va[i][1][None].to(dev)) for i in range(len(va))])
    res={'l1':float(np.mean(l1s)),'psnr':float(np.mean(ps)),'sharp':float(np.mean(sh)),'target_sharp':float(sh_t),'sec':time.time()-t0}
    print(f'[{name}] eval {res}', flush=True)
    torch.save(G.state_dict(), OUT/f'realgan_{name}_G.pt')
    torch.save(D.state_dict(), OUT/f'realgan_{name}_D.pt')
    return G, res

if __name__=='__main__':
    out={}; models={}
    for name,style in [('base3_gan',False), ('base3_style_gan',True)]:
        G,res=run(name,style,steps=4000)
        out[name]=res; models[name]=G
    (OUT/'real_gan_results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    # visual grid
    import cv2
    from PIL import Image
    va=te.DS('val',False); dev=torch.device('cuda')
    sel=[0,1,2,150,151,152]
    rows=[]
    with torch.no_grad():
        for i in sel:
            x=va[i][0][None].to(dev)
            imgs=[(va[i][0].permute(1,2,0).numpy()*255).astype(np.uint8)]
            for name in ['base3_gan','base3_style_gan']:
                y=models[name](x)
                imgs.append((y[0].clamp(0,1).cpu().permute(1,2,0).numpy()*255).astype(np.uint8))
            imgs.append(va[i][1].permute(1,2,0).numpy().astype(np.uint8))
            rows.append(np.concatenate(imgs,axis=1))
    Image.fromarray(np.concatenate(rows,axis=0)).save(OUT/'real_gan_compare.png')
    print('saved', OUT/'real_gan_compare.png')
