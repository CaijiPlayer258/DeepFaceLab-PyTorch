# -*- coding: utf-8 -*-
"""Test retrieval detail memory on actual face-swap decoder_src output (dst pose, src identity)."""
import sys, zipfile, io, random, json
from pathlib import Path
import numpy as np, torch, cv2, torch.nn.functional as F
from PIL import Image
ROOT=Path(r'D:\MyProject\DeepFaceLab-PyTorch-4.1')
sys.path.insert(0, str(ROOT/'app'/'engine'))
import core.leras.layers, core.leras.models.ModelBase
from core.leras import nn as lnn
from core.leras.archis.DeepFakeArchi import DeepFakeArchi
dev=torch.device('cuda'); lnn.device=dev
arch=DeepFakeArchi(256,use_bf16=False,opts='ud',skip_mode='color')
enc=arch.Encoder(3,64); enc.build()
inter=arch.Inter(enc.get_out_ch()*(enc.get_out_res(256)**2),128,128); inter.build()
dec_src=arch.Decoder(inter.get_out_ch(),128,16); dec_src.build()
skip_src=arch.SkipFusion('color',64,128); skip_src.build()
B=ROOT/'workspace/model_backups/Skip256Color_branchD_best_20261229-210251'
def load(mod,name):
    z=zipfile.ZipFile(B/f'Skip256Color_SAEHD_{name}.pth')
    names=sorted([n for n in z.namelist() if n.endswith('.npy')],key=lambda x:int(x.split('_')[-1].split('.')[0]))
    ws=mod.get_weights(); assert len(names)==len(ws)
    with torch.no_grad():
        for n,p in zip(names,ws):
            a=np.load(io.BytesIO(z.read(n)))
            p.copy_(torch.from_numpy(a).to(device=p.device,dtype=p.dtype))
for mod,nm in [(enc,'encoder'),(inter,'inter'),(dec_src,'decoder_src'),(skip_src,'skip_src')]:
    load(mod,nm); mod.eval()
ROIS={'eye_l':(92,120,220,248),'eye_r':(292,120,420,248),'mouth':(192,284,320,412)}
DATA=ROOT/'workspace/experiments/real_roi_detail/data'
in_bank=np.load(DATA/'train_in64.npy',mmap_mode='r')[:1500]
tg_bank=np.load(DATA/'train_tg64.npy',mmap_mode='r')[:1500]
def to_t(a): return torch.from_numpy(a.copy()).permute(0,3,1,2).float()/255.0
xbank=to_t(in_bank).to(dev); ybank=to_t(tg_bank).to(dev)
fb=F.adaptive_avg_pool2d(xbank,16).flatten(1)
def sharp(x):
    g=x.mean(1,keepdim=True); k=torch.tensor([[0,1,0],[1,-4,1],[0,1,0]],dtype=x.dtype,device=x.device).view(1,1,3,3)
    return F.conv2d(g,k,padding=1).abs().mean().item()
# dst val files from split
rng=random.Random(20261231); src_files=list((ROOT/'workspace/haixiu7').glob('*.jpg')); dst_files=list((ROOT/'workspace/data_dst/aligned').glob('*.jpg'))
rng.shuffle(src_files); rng.shuffle(dst_files)
val_dst=dst_files[1000:1060]  # 60 dst faces
queries=[]; feats=[]; inputs=[]; sharp_in=[]
for p in val_dst:
    im=cv2.imread(str(p),cv2.IMREAD_COLOR)
    t256=cv2.resize(im,(256,256),interpolation=cv2.INTER_AREA)
    x=torch.from_numpy(t256).permute(2,0,1)[None].float().to(dev)/255.0
    with torch.no_grad():
        e,sk=enc(x,return_skips=True); z=inter(e)
        out,m,feat=dec_src(z,skip_src(sk),return_feat=True)
    pred=out[0].clamp(0,1).cpu().permute(1,2,0).numpy()
    pred_rgb=cv2.cvtColor((pred*255).astype(np.uint8),cv2.COLOR_BGR2RGB)
    for rname,(x0,y0,x1,y1) in ROIS.items():
        q=pred_rgb[y0//2:y1//2,x0//2:x1//2].copy()
        queries.append(q)
queries_t=to_t(np.stack(queries)).to(dev)
fq=F.adaptive_avg_pool2d(queries_t,16).flatten(1)
print('queries',len(queries),flush=True)
res={}; outputs={}
for alpha in (0.5,0.75,1.0):
    l1s=[]; sh=[]; dists=[]; outs=[]
    with torch.no_grad():
        for i in range(len(queries_t)):
            roi=i%3; idxs=torch.arange(roi,1500,3,device=dev)
            d=((fb[idxs]-fq[i][None]).pow(2).mean(1)); mind=d.min().item(); j=idxs[d.argmin()]
            o=((1-alpha)*queries_t[i][None]+alpha*ybank[j][None]).clamp(0,1)
            outs.append(o[0]); sh.append(sharp(o)); dists.append(mind)
    res[f'alpha{alpha}']={'sharp':float(np.mean(sh)),'nn_mse':float(np.mean(dists))}
    outputs[alpha]=outs
# self-recon queries NN distance baseline for comparison
in_va=np.load(DATA/'val_in64.npy',mmap_mode='r')[:150]; xq=to_t(in_va).to(dev); fq2=F.adaptive_avg_pool2d(xq,16).flatten(1)
dists=[]
with torch.no_grad():
    for i in range(len(xq)):
        roi=i%3; idxs=torch.arange(roi,1500,3,device=dev)
        dists.append(((fb[idxs]-fq2[i][None]).pow(2).mean(1)).min().item())
res['self_val_nn_mse']=float(np.mean(dists))
res['swap_input_sharp']=float(np.mean([sharp(queries_t[i][None]) for i in range(len(queries_t))]))
res['bank_target_sharp']=float(np.mean([sharp(ybank[i][None]) for i in range(1500)]))
print(json.dumps(res,indent=2),flush=True)
(ROOT/'workspace/experiments/real_roi_detail/swap_retrieval_results.json').write_text(json.dumps(res,indent=2),encoding='utf-8')
# visual
rows=[]
for i in [0,1,2,3,4,5]:
    imgs=[queries[i]]
    for alpha in (0.5,1.0):
        o=outputs[alpha][i].cpu().permute(1,2,0).numpy(); imgs.append((o*255).astype(np.uint8))
    rows.append(np.concatenate(imgs,axis=1))
Image.fromarray(np.concatenate(rows,axis=0)).save(ROOT/'workspace/experiments/real_roi_detail/swap_retrieval_compare.png')
print('saved')
