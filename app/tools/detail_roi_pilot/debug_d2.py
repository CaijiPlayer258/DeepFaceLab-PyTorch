# -*- coding: utf-8 -*-
import sys, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
ROOT=Path(r'D:\MyProject\DeepFaceLab-PyTorch-4.1')
sys.path.insert(0,str(ROOT/'app'/'tools'/'detail_roi_pilot'))
import train_eval as te
te.DATA=ROOT/'workspace/experiments/real_roi_detail/data'
from real_gan_pilot import PatchD, Base3
from torch.utils.data import DataLoader
dev=torch.device('cuda')
tr=te.DS('train',True); dl=DataLoader(tr,batch_size=16,shuffle=True,num_workers=0)
G=Base3(style=False).to(dev); G.load_state_dict(torch.load(ROOT/'workspace/experiments/real_roi_detail/realgan_base3_gan_G.pt', map_location='cpu', weights_only=True)); G.eval()
for ch, lr in [(32,2e-4),(64,2e-4)]:
    D=PatchD(ch).to(dev); opt=torch.optim.Adam(D.parameters(),lr=lr,betas=(0.5,0.999))
    step=0
    for a,t64,t128 in dl:
        if step>=300: break
        a=a.to(dev); t=t64.to(dev)
        with torch.no_grad(): fake=G(a)
        opt.zero_grad(set_to_none=True)
        dr=D(t); df=D(fake)
        loss=F.relu(1.0-dr).mean()+F.relu(1.0+df).mean()
        loss.backward(); opt.step(); step+=1
        if step%50==0:
            with torch.no_grad(): print(ch, step, 'loss',round(loss.item(),3),'dr',round(D(t).mean().item(),2),'df',round(D(fake).mean().item(),2))
