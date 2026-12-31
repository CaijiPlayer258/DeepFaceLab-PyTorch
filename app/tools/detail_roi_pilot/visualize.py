# -*- coding: utf-8 -*-
import sys, json, math
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
import cv2
from PIL import Image
ROOT=Path(r'D:\MyProject\DeepFaceLab-PyTorch-4.1')
sys.path.insert(0, str(ROOT/'app'/'tools'/'detail_roi_pilot'))
from train_eval import BaseNet, ROINet, DATA, OUT
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ck=torch.load(OUT/'pilot_models.pt', map_location='cpu', weights_only=True)
models={}
for name, cls in [('base64', BaseNet), ('roi2x', lambda: ROINet(style=False)), ('roi2x_style', lambda: ROINet(style=True))]:
    m=cls().to(device); m.load_state_dict(ck[name]); m.eval(); models[name]=m
in64=np.load(DATA/'val_in64.npy', mmap_mode='r'); tg64=np.load(DATA/'val_tg64.npy', mmap_mode='r'); tg128=np.load(DATA/'val_tg128.npy', mmap_mode='r')
# metrics high-res & local gradient energy on val subset
idxs=np.arange(len(in64))
def to_t(a): return torch.from_numpy(a.copy()).permute(2,0,1)[None].float().to(device)/255.0
def sharp(a):
    g=cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return float(np.mean(np.abs(cv2.Laplacian(g, cv2.CV_32F))))
stats={}
with torch.no_grad():
    for name,m in models.items():
        l1s=[]; ps=[]; l1h=[]; sh=[]
        for i in idxs:
            x=to_t(in64[i]); y=m(x)
            if name=='base64':
                out=y
                l1=(out - to_t(tg64[i])).abs().mean().item()
            else:
                out=F.interpolate(y, size=(64,64), mode='area')
                l1=(out - to_t(tg64[i])).abs().mean().item()
                y128=(y[0].clamp(0,1).cpu().permute(1,2,0).numpy()*255).astype(np.uint8)
                l1h.append(float(np.mean(np.abs(y128.astype(np.float32)-tg128[i].astype(np.float32)))/255.0))
            l1s.append(l1)
            out64=(out[0].clamp(0,1).cpu().permute(1,2,0).numpy()*255).astype(np.uint8)
            sh.append(sharp(out64))
        stats[name]={'l1':float(np.mean(l1s)), 'sharp':float(np.mean(sh))}
        if l1h: stats[name]['l1_highres128']=float(np.mean(l1h))
    stats['target']={'l1':0.0,'sharp':float(np.mean([sharp(tg64[i]) for i in idxs]))}
print(json.dumps(stats, indent=2))
(OUT/'visual_stats.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding='utf-8')
# make visual grid: rows samples, columns input, base, roi2x, roi2x_style, target, roi128->down
sel=[0,1,2, len(in64)//3, len(in64)//3+1, len(in64)//3+2]
cols=['input64','base64','roi2x','roi2x_style','target64','roi128_down']
rows=[]
with torch.no_grad():
    for i in sel:
        xa=in64[i]
        t=to_t(xa)
        imgs=[xa]
        for name in ['base64','roi2x','roi2x_style']:
            y=models[name](t)
            if name=='base64':
                o=(y[0].clamp(0,1).cpu().permute(1,2,0).numpy()*255).astype(np.uint8)
            else:
                o=(F.interpolate(y, size=(64,64), mode='area')[0].clamp(0,1).cpu().permute(1,2,0).numpy()*255).astype(np.uint8)
            imgs.append(o)
        imgs.append(tg64[i])
        y=models['roi2x_style'](t)
        o=(F.interpolate(y, size=(64,64), mode='area')[0].clamp(0,1).cpu().permute(1,2,0).numpy()*255).astype(np.uint8)
        imgs.append(o)
        # label bar
        row=np.concatenate(imgs, axis=1)
        rows.append(row)
grid=np.concatenate(rows, axis=0)
# upscale 2x for visibility
grid=cv2.resize(grid, (grid.shape[1]*2, grid.shape[0]*2), interpolation=cv2.INTER_NEAREST)
Image.fromarray(grid).save(OUT/'pilot_compare.png')
print('saved', OUT/'pilot_compare.png', grid.shape)
