# -*- coding: utf-8 -*-
"""Extract real DF-UD pre-detail decoder outputs -> ROI crops for detail pilot.
Uses backup Skip256Color branch D weights (decoder_src/dst + skip fusion).
"""
import sys, zipfile, io, random, json, time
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
dec_dst=arch.Decoder(inter.get_out_ch(),128,16); dec_dst.build()
skip_src=arch.SkipFusion('color',64,128); skip_src.build()
skip_dst=arch.SkipFusion('color',64,128); skip_dst.build()
B=Path(r'D:\MyProject\DeepFaceLab-PyTorch-4.1\workspace\model_backups\Skip256Color_branchD_best_20261229-210251')
def load(mod, name):
    z=zipfile.ZipFile(B/f'Skip256Color_SAEHD_{name}.pth')
    names=sorted([n for n in z.namelist() if n.endswith('.npy')], key=lambda x:int(x.split('_')[-1].split('.')[0]))
    ws=mod.get_weights(); assert len(names)==len(ws), (name,len(names),len(ws))
    with torch.no_grad():
        for n,p in zip(names,ws):
            a=np.load(io.BytesIO(z.read(n)))
            if tuple(a.shape)!=tuple(p.shape): raise RuntimeError((name,a.shape,p.shape))
            p.copy_(torch.from_numpy(a).to(device=p.device,dtype=p.dtype))
for mod,nm in [(enc,'encoder'),(inter,'inter'),(dec_src,'decoder_src'),(dec_dst,'decoder_dst'),(skip_src,'skip_src'),(skip_dst,'skip_dst')]:
    load(mod,nm); mod.eval()
ROIS={'eye_l':(92,120,220,248),'eye_r':(292,120,420,248),'mouth':(192,284,320,412)}
def prep(path, is_src):
    im=cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im.shape[:2]!=(512,512): im=cv2.resize(im,(512,512),interpolation=cv2.INTER_AREA)
    t256=cv2.resize(im,(256,256),interpolation=cv2.INTER_AREA)
    x=torch.from_numpy(t256).permute(2,0,1)[None].float().to(device)/255.0
    with torch.no_grad():
        e,sk=enc(x,return_skips=True); z=inter(e)
        dec=dec_src if is_src else dec_dst; skf=skip_src if is_src else skip_dst
        out,m,feat=dec(z,skf(sk),return_feat=True)
    pred=out[0].clamp(0,1).cpu().permute(1,2,0).numpy()
    # BGR -> RGB for storage
    pred_rgb=cv2.cvtColor((pred*255).astype(np.uint8), cv2.COLOR_BGR2RGB)
    t256_rgb=cv2.cvtColor(t256, cv2.COLOR_BGR2RGB)
    im_rgb=cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    crops=[]
    for rname,(x0,y0,x1,y1) in ROIS.items():
        t128=im_rgb[y0:y1,x0:x1]
        t64=t256_rgb[y0//2:y1//2, x0//2:x1//2]
        p64=pred_rgb[y0//2:y1//2, x0//2:x1//2]
        crops.append((p64,t64,t128))
    return crops,pred_rgb,t256_rgb

def main():
    rng=random.Random(20261231)
    src_files=list((ROOT/'workspace/haixiu7').glob('*.jpg')); dst_files=list((ROOT/'workspace/data_dst/aligned').glob('*.jpg'))
    rng.shuffle(src_files); rng.shuffle(dst_files)
    splits={'train': [(p,True) for p in src_files[:500]]+[(p,False) for p in dst_files[:1000]],
            'val': [(p,True) for p in src_files[500:550]]+[(p,False) for p in dst_files[1000:1100]]}
    OUT=ROOT/'workspace/experiments/real_roi_detail/data'; OUT.mkdir(parents=True,exist_ok=True)
    for split,items in splits.items():
        n=len(items)*3
        in64=np.lib.format.open_memmap(str(OUT/f'{split}_in64.npy'),mode='w+',dtype=np.uint8,shape=(n,64,64,3))
        tg64=np.lib.format.open_memmap(str(OUT/f'{split}_tg64.npy'),mode='w+',dtype=np.uint8,shape=(n,64,64,3))
        tg128=np.lib.format.open_memmap(str(OUT/f'{split}_tg128.npy'),mode='w+',dtype=np.uint8,shape=(n,128,128,3))
        t0=time.time(); vis=[]
        for i,(p,is_src) in enumerate(items):
            crops,pr,tg=prep(p,is_src)
            for ri,(a,b,c) in enumerate(crops):
                j=i*3+ri; in64[j]=a; tg64[j]=b; tg128[j]=c
            if i<3:
                vis.append(np.concatenate([tg,pr],axis=1))
            if (i+1)%200==0: print(split,i+1,'/',len(items),'sec',round(time.time()-t0,1),flush=True)
        in64.flush();tg64.flush();tg128.flush()
        print(split,'done',n,flush=True)
        if vis: Image.fromarray(np.concatenate(vis,axis=0)).save(OUT/f'{split}_real_check.png')
    (OUT/'manifest.json').write_text(json.dumps({'rois':ROIS,'train_faces':1500,'val_faces':150,'seed':20261231,'source':'branch D pred_pre'},indent=2),encoding='utf-8')
if __name__=='__main__': main()
