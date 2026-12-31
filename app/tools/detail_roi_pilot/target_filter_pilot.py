# -*- coding: utf-8 -*-
"""Alternative route: train 256 detail head against a sharper 512->256 resampling target.
Tests INTER_AREA (standard) vs INTER_LANCZOS4 target on real pred_pre ROI crops.
"""
import json, time, sys
from pathlib import Path
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
ROOT=Path(r'D:\MyProject\DeepFaceLab-PyTorch-4.1')
sys.path.insert(0, str(ROOT/'app'/'tools'/'detail_roi_pilot'))
import train_eval as te
from train_eval import ResBlock, coord_grid, psnr
te.DATA=ROOT/'workspace/experiments/real_roi_detail/data'
OUT=ROOT/'workspace/experiments/real_roi_detail'

class Base3(nn.Module):
    def __init__(self,c=32):
        super().__init__()
        self.stem=nn.Conv2d(5,c,3,padding=1)
        self.r1=ResBlock(c); self.r2=ResBlock(c); self.r3=ResBlock(c)
        self.out=nn.Conv2d(c,3,3,padding=1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
    def forward(self,x):
        xs,ys=coord_grid(*x.shape[-2:],x.device,x.dtype)
        h=torch.cat([x,xs.expand(x.shape[0],-1,-1,-1),ys.expand(x.shape[0],-1,-1,-1)],1)
        h=F.leaky_relu(self.stem(h),0.1); h=self.r3(self.r2(self.r1(h)))
        return torch.clamp(x+0.15*torch.tanh(self.out(h)/0.15),0,1)

def sharp(x):
    g=x.mean(1,keepdim=True); k=torch.tensor([[0,1,0],[1,-4,1],[0,1,0]],dtype=x.dtype,device=x.device).view(1,1,3,3)
    return F.conv2d(g,k,padding=1).abs().mean().item()

def make_target(split):
    p=ROOT/f'workspace/experiments/real_roi_detail/data/{split}_tg128.npy'
    t128=np.load(p,mmap_mode='r')
    out=np.empty((len(t128),64,64,3),np.uint8)
    for i in range(len(t128)):
        out[i]=cv2.resize(t128[i],(64,64),interpolation=cv2.INTER_LANCZOS4)
    return out

def ds(split, lz):
    class D(torch.utils.data.Dataset):
        def __init__(self):
            self.in64=np.load(te.DATA/f'{split}_in64.npy',mmap_mode='r')
            self.tg64=lz if lz is not None else np.load(te.DATA/f'{split}_tg64.npy',mmap_mode='r')
        def __len__(self): return len(self.in64)
        def __getitem__(self,i):
            return (torch.from_numpy(self.in64[i].copy()).permute(2,0,1).float()/255.0,
                    torch.from_numpy(self.tg64[i].copy()).permute(2,0,1).float()/255.0)
    return D()

def main(steps=5000):
    if not (ROOT/'workspace/experiments/real_roi_detail/data/train_tg64_lanczos.npy').exists():
        print('building lanczos targets...',flush=True)
        np.save(OUT.parent/'real_roi_detail'/'data'/'train_tg64_lanczos.npy', make_target('train'))
        np.save(OUT.parent/'real_roi_detail'/'data'/'val_tg64_lanczos.npy', make_target('val'))
    tr_lz=np.load(te.DATA/'train_tg64_lanczos.npy',mmap_mode='r'); va_lz=np.load(te.DATA/'val_tg64_lanczos.npy',mmap_mode='r')
    std=te.DS('val',False)
    # target sharpness compare
    dev=torch.device('cuda')
    sh_area=float(np.mean([sharp(std[i][1][None].to(dev)) for i in range(len(std))]))
    sh_lz=float(np.mean([sharp(torch.from_numpy(va_lz[i]).permute(2,0,1)[None].float().to(dev)/255.0) for i in range(len(std))]))
    print('target sharp area',round(sh_area,5),'lanczos',round(sh_lz,5),flush=True)
    torch.manual_seed(42); np.random.seed(42)
    tr=ds('train',tr_lz); va=ds('val',std.tg64)  # eval against standard target
    G=Base3().to(dev); opt=torch.optim.Adam(G.parameters(),lr=2e-4,betas=(0.9,0.99)); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=steps,eta_min=2e-5)
    rng=np.random.default_rng(42); t0=time.time()
    for step in range(1,steps+1):
        idx=rng.integers(0,len(tr),size=16); arr=[tr[int(i)] for i in idx]
        a=torch.stack([x[0] for x in arr]).to(dev); t=torch.stack([x[1] for x in arr]).to(dev)
        y=G(a); loss=F.l1_loss(y,t); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if step%1000==0: print('lanczos',step,round(loss.item(),4),flush=True)
    G.eval(); l1s=[];ps=[];sh=[]; l1lz=[]; shlz=[]
    with torch.no_grad():
        for i in range(len(std)):
            x,y64,y128=std[i]; y=G(x[None].to(dev)).clamp(0,1)
            l1s.append((y-y64[None].to(dev)).abs().mean().item()); ps.append(psnr(y,y64[None].to(dev))); sh.append(sharp(y))
            ylz=torch.from_numpy(va_lz[i]).permute(2,0,1)[None].float().to(dev)/255.0
            l1lz.append((y-ylz).abs().mean().item()); shlz.append(sharp(ylz))
    res={'train_target':'lanczos','val_against':'standard_area','l1':float(np.mean(l1s)),'psnr':float(np.mean(ps)),'sharp':float(np.mean(sh)),'target_std_sharp':sh_area,'target_lz_sharp':sh_lz,'l1_vs_lz':float(np.mean(l1lz)),'sec':time.time()-t0}
    print(json.dumps(res,indent=2),flush=True)
    (OUT/'target_filter_results.json').write_text(json.dumps(res,indent=2),encoding='utf-8')
    torch.save(G.state_dict(),OUT/'target_lanczos_base3.pt')
    from PIL import Image
    sel=[0,1,2,150,151,152]; rows=[]
    with torch.no_grad():
        for i in sel:
            x=std[i][0][None].to(dev); y=G(x)
            imgs=[(std[i][0].permute(1,2,0).numpy()*255).astype(np.uint8),
                  (y[0].clamp(0,1).cpu().permute(1,2,0).numpy()*255).astype(np.uint8),
                  va_lz[i], std[i][1].numpy().astype(np.uint8)]
            rows.append(np.concatenate(imgs,axis=1))
    Image.fromarray(np.concatenate(rows,axis=0)).save(OUT/'target_filter_compare.png')
    print('saved')
if __name__=='__main__': main()
