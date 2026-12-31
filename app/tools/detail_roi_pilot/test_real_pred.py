# -*- coding: utf-8 -*-
"""Load backup branch D decoder and inspect real pred_pre vs target."""
import sys, zipfile, io
from pathlib import Path
import numpy as np, torch, cv2
from PIL import Image
ROOT=Path(r'D:\MyProject\DeepFaceLab-PyTorch-4.1')
sys.path.insert(0, str(ROOT/'app'/'engine'))
import core.leras.layers, core.leras.models.ModelBase
from core.leras import nn as lnn
from core.leras.archis.DeepFakeArchi import DeepFakeArchi
device=torch.device('cuda'); lnn.device=device
arch=DeepFakeArchi(256, use_bf16=False, opts='ud', skip_mode='color')
enc=arch.Encoder(3,64); enc.build()
inter=arch.Inter(enc.get_out_ch()*(enc.get_out_res(256)**2),128,128); inter.build()
dec_src=arch.Decoder(inter.get_out_ch(),128,16); dec_src.build()
skip_src=arch.SkipFusion('color',64,128); skip_src.build()
B=Path(r'D:\MyProject\DeepFaceLab-PyTorch-4.1\workspace\model_backups\Skip256Color_branchD_best_20261229-210251')
def load(mod, name):
    z=zipfile.ZipFile(B/f'Skip256Color_SAEHD_{name}.pth')
    names=sorted([n for n in z.namelist() if n.endswith('.npy')], key=lambda x:int(x.split('_')[-1].split('.')[0]))
    ws=mod.get_weights()
    assert len(names)==len(ws), (name,len(names),len(ws))
    with torch.no_grad():
        for n,p in zip(names,ws):
            a=np.load(io.BytesIO(z.read(n)))
            if tuple(a.shape)!=tuple(p.shape):
                raise RuntimeError(f'{name} shape {a.shape} vs {p.shape}')
            p.copy_(torch.from_numpy(a).to(device=p.device, dtype=p.dtype))
load(enc,'encoder'); load(inter,'inter'); load(dec_src,'decoder_src'); load(skip_src,'skip_src')
for m in (enc,inter,dec_src,skip_src): m.eval()
def run(path, face='dst'):
    im=cv2.imread(str(path), cv2.IMREAD_COLOR)  # BGR, matches DFL sample loader
    t256=cv2.resize(im,(256,256),interpolation=cv2.INTER_AREA)
    x=torch.from_numpy(t256).permute(2,0,1)[None].float().to(device)/255.0
    with torch.no_grad():
        e,sk=enc(x,return_skips=True); z=inter(e); sa=skip_src(sk)
        out,m,feat=dec_src(z,sa,return_feat=True)
    pred_bgr=out[0].clamp(0,1).cpu().permute(1,2,0).numpy()
    tgt=t256.astype(np.float32)/255.0
    l1=float(np.abs(pred_bgr-tgt).mean())
    print(path.name,'l1',round(l1,4),'pred range',pred_bgr.min(),pred_bgr.max())
    pred_rgb=cv2.cvtColor(np.clip(pred_bgr*255,0,255).astype(np.uint8), cv2.COLOR_BGR2RGB)
    tgt_rgb=cv2.cvtColor(t256, cv2.COLOR_BGR2RGB)
    return (pred_rgb, tgt_rgb)
d=cv2.imread(str(ROOT/'workspace/data_dst/aligned/sorted_00000_00000.jpg'), cv2.IMREAD_COLOR)
s=cv2.imread(str(ROOT/'workspace/haixiu7/0.jpg'), cv2.IMREAD_COLOR)
trains=[ROOT/'workspace/data_dst/aligned/sorted_00000_00000.jpg', ROOT/'workspace/haixiu7/0.jpg']
outs=[]
for p in trains:
    pr,tg=run(p)
    outs.append(np.concatenate([tg,pr],axis=1))
Image.fromarray(np.concatenate(outs,axis=0)).save(ROOT/'workspace/experiments/roi_detail/real_pred_check.png')
print('saved')
