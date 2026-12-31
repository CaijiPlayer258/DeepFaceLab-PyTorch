# -*- coding: utf-8 -*-
import sys, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
ROOT=Path(r'D:\MyProject\DeepFaceLab-PyTorch-4.1')
sys.path.insert(0,str(ROOT/'app'/'tools'/'detail_roi_pilot'))
import train_eval as te
te.DATA=ROOT/'workspace/experiments/real_roi_detail/data'
from real_gan_pilot import PatchD
from torch.utils.data import DataLoader
dev=torch.device('cuda')
tr=te.DS('train',True)
dl=DataLoader(tr,batch_size=16,shuffle=True,num_workers=0)
D=PatchD(32).to(dev); opt=torch.optim.Adam(D.parameters(),lr=1e-4,betas=(0.5,0.999))
for step,(a,t64,t128) in enumerate(dl):
    if step>=30: break
    t=t64.to(dev)
    fake=F.avg_pool2d(a.to(dev),3,stride=1,padding=1)  # blur as fake
    opt.zero_grad(set_to_none=True)
    dr=D(t); df=D(fake)
    loss=F.relu(1.0-dr).mean()+F.relu(1.0+df).mean()
    loss.backward()
    gn=sum(p.grad.abs().sum().item() for p in D.parameters() if p.grad is not None)
    opt.step()
    if step%5==0: print(step, 'loss',round(loss.item(),3),'dr',round(dr.mean().item(),3),'df',round(df.mean().item(),3),'grad',round(gn,2),'outshape',tuple(dr.shape))
