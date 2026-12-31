# -*- coding: utf-8 -*-
"""Improve exemplar retrieval key for swap: compare bank input-key vs bank target-lowsim key."""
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
            a=np.load(io.BytesIO(z.read(n))); p.copy_(torch.from_numpy(a).to(device=p.device,dtype=p.dtype))
for mod,nm in [(enc,'encoder'),(inter,'inter'),(dec_src,'decoder_src'),(skip_src,'skip_src')]: load(mod,nm); mod.eval()
ROIS={'eye_l':(92,120,220,248),'eye_r':(292,120,420,248),'mouth':(192,284,320,412)}
DATA=ROOT/'workspace/experiments/real_roi_detail/data'
in_bank=torch.from_numpy(np.load(DATA/'train_in64.npy',mmap_mode='r')[:1500].copy()).permute(0,3,1,2).float().to(dev)/255.0
tg_bank=torch.from_numpy(np.load(DATA/'train_tg64.npy',mmap_mode='r')[:1500].copy()).permute(0,3,1,2).float().to(dev)/255.0
rng=random.Random(20261231); src_files=list((ROOT/'workspace/haixiu7').glob('*.jpg')); dst_files=list((ROOT/'workspace/data_dst/aligned').glob('*.jpg'))
rng.shuffle(src_files); rng.shuffle(dst_files); val_dst=dst_files[1000:1060]
queries=[]
for p in val_dst:
    im=cv2.imread(str(p),cv2.IMREAD_COLOR); t256=cv2.resize(im,(256,256),interpolation=cv2.INTER_AREA)
    x=torch.from_numpy(t256).permute(2,0,1)[None].float().to(dev)/255.0
    with torch.no_grad():
        e,sk=enc(x,return_skips=True); z=inter(e); out,m,feat=dec_src(z,skip_src(sk),return_feat=True)
    pred_rgb=cv2.cvtColor((out[0].clamp(0,1).cpu().permute(1,2,0).numpy()*255).astype(np.uint8),cv2.COLOR_BGR2RGB)
    for rname,(x0,y0,x1,y1) in ROIS.items(): queries.append(pred_rgb[y0//2:y1//2,x0//2:x1//2].copy())
q=torch.from_numpy(np.stack(queries)).permute(0,3,1,2).float().to(dev)/255.0
# features at 8x8 and 16x16
def feat(x,sz): return F.adaptive_avg_pool2d(x,sz).flatten(1)
fq16=feat(q,16)
# For target-bank key use a blurred/downsampled representation resized back? just feature at sz from target64.
results={}; outs_best={}
for sz in (8,16):
    fi=feat(in_bank,sz); ft=feat(tg_bank,sz); fq=feat(q,sz)
    # optional normalize per feature (mean/std) to ignore color
    def norm(f): return (f-f.mean(1,keepdim=True))/(f.std(1,keepdim=True)+1e-5)
    variants={
      'in': (fi,fq),
      'tg': (ft,fq),
      'in+tg': (torch.cat([fi,ft],1), torch.cat([fq,fq],1)),
      'in_norm': (norm(fi), norm(fq)),
      'tg_norm': (norm(ft), norm(fq)),
    }
    for name,(fb,fqq) in variants.items():
        dists=[]; align=[]; sharp=[]
        with torch.no_grad():
            for i in range(len(q)):
                roi=i%3; idxs=torch.arange(roi,1500,3,device=dev)
                d=((fb[idxs]-fqq[i][None]).pow(2).mean(1)); j=idxs[d.argmin()]
                dists.append(d.min().item())
                # alignment: low-pass retrieved target vs query at 16x16
                f_ret=feat(tg_bank[j][None],16)
                align.append((f_ret-fq16[i][None]).pow(2).mean().item())
                alpha=0.75; o=((1-alpha)*q[i][None]+alpha*tg_bank[j][None]).clamp(0,1)
                g=o.mean(1,keepdim=True); k=torch.tensor([[0,1,0],[1,-4,1],[0,1,0]],dtype=o.dtype,device=dev).view(1,1,3,3)
                sharp.append(F.conv2d(g,k,padding=1).abs().mean().item())
        results[f'{name}_{sz}']={'nn_mse':float(np.mean(dists)),'align_mse':float(np.mean(align)),'sharp_a075':float(np.mean(sharp))}
        print(f'{name}_{sz}',results[f'{name}_{sz}'],flush=True)
        if name in ('in','tg') and sz==16:
            # save outputs for visual later? compute again quick
            pass
print(json.dumps(results,indent=2))
(ROOT/'workspace/experiments/real_roi_detail/swap_retrieval_v2_results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
