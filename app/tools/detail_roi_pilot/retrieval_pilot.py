# -*- coding: utf-8 -*-
"""Alternative route: identity-specific high-res exemplar memory (nearest-neighbor retrieval).
Query = pred_pre ROI crop; bank = train src identity sharp target64 crops (same identity, same ROI).
Proof direction: conditional mean loses detail; discrete/exemplar memory can output non-mean sharp
patterns; rate-distortion/memory tradeoff. Measures oracle upper bound of retrieval.
"""
import json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
ROOT=Path(r'D:\MyProject\DeepFaceLab-PyTorch-4.1')
sys.path.insert(0, str(ROOT/'app'/'tools'/'detail_roi_pilot'))
import train_eval as te
from train_eval import psnr, OUT
te.DATA=ROOT/'workspace/experiments/real_roi_detail/data'
OUT=ROOT/'workspace/experiments/real_roi_detail'
# src crops: first 1500 train (500 faces*3), first 150 val (50 faces*3), ROIs repeated [eye_l,eye_r,mouth]
in_tr=np.load(te.DATA/'train_in64.npy',mmap_mode='r')[:1500]
tg_tr=np.load(te.DATA/'train_tg64.npy',mmap_mode='r')[:1500]
in_va=np.load(te.DATA/'val_in64.npy',mmap_mode='r')[:150]
tg_va=np.load(te.DATA/'val_tg64.npy',mmap_mode='r')[:150]

def to_t(a): return torch.from_numpy(a.copy()).permute(0,3,1,2).float()/255.0
def sharp(x):
    g=x.mean(1,keepdim=True); k=torch.tensor([[0,1,0],[1,-4,1],[0,1,0]],dtype=x.dtype,device=x.device).view(1,1,3,3)
    return F.conv2d(g,k,padding=1).abs().mean().item()

def main():
    dev=torch.device('cuda')
    xbank=to_t(in_tr).to(dev); ybank=to_t(tg_tr).to(dev); xq=to_t(in_va).to(dev); yq=to_t(tg_va).to(dev)
    # features: downsampled 16x16 RGB (768) + maybe 32x32? choose 16 area
    fb=F.adaptive_avg_pool2d(xbank,16).flatten(1)
    fq=F.adaptive_avg_pool2d(xq,16).flatten(1)
    # per ROI nearest neighbor
    res={}
    outputs={}
    for alpha in (1.0,0.75,0.5,0.25):
        l1s=[];ps=[];sh=[];outs=[]
        with torch.no_grad():
            for i in range(len(xq)):
                roi=i%3
                idxs=torch.arange(roi,len(xbank),3,device=dev)
                dist=((fb[idxs]-fq[i][None]).pow(2).mean(1))
                j=idxs[dist.argmin()]
                o=(1-alpha)*xq[i][None] + alpha*ybank[j][None]
                o=o.clamp(0,1); outs.append(o[0])
                l1s.append((o-yq[i][None]).abs().mean().item()); ps.append(psnr(o,yq[i][None])); sh.append(sharp(o))
        # target sharp
        sht=float(np.mean([sharp(yq[i][None]) for i in range(len(yq))]))
        res[f'alpha{alpha}']={'l1':float(np.mean(l1s)),'psnr':float(np.mean(ps)),'sharp':float(np.mean(sh)),'target_sharp':sht}
        outputs[alpha]=outs
        print(alpha,res[f'alpha{alpha}'],flush=True)
    # baseline input / target
    res['input']={'l1':float((xq-yq).abs().mean()),'psnr':psnr(xq,yq),'sharp':float(np.mean([sharp(xq[i][None]) for i in range(len(xq))])),'target_sharp':float(np.mean([sharp(yq[i][None]) for i in range(len(yq))]))}
    # Base3 model eval on src subset for reference if available
    try:
        from real_aux_pilot import BaseAux
        G=BaseAux(aux=False).to(dev); G.load_state_dict(torch.load(OUT/'aux_base3.pt',map_location='cpu',weights_only=True)); G.eval()
        l1s=[];ps=[];sh=[]
        with torch.no_grad():
            for i in range(len(xq)):
                o,_=G(xq[i][None]); o=o.clamp(0,1)
                l1s.append((o-yq[i][None]).abs().mean().item()); ps.append(psnr(o,yq[i][None])); sh.append(sharp(o))
        res['base3_model']={'l1':float(np.mean(l1s)),'psnr':float(np.mean(ps)),'sharp':float(np.mean(sh))}
    except Exception as e: print('base eval fail',e)
    # speed benchmark retrieval: 500 entries x 768 dim per ROI on GPU
    with torch.no_grad():
        torch.cuda.synchronize(); e0=torch.cuda.Event(enable_timing=True); e1=torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(200):
            for roi in range(3):
                idxs=torch.arange(roi,1500,3,device=dev)
                d=((fb[idxs]-fq[0][None]).pow(2).mean(1)); j=idxs[d.argmin()]
        e1.record(); e1.synchronize(); ms=e0.elapsed_time(e1)/200.0
    res['speed_ms_3rois_bank1500']=ms
    print(json.dumps(res,indent=2),flush=True)
    (OUT/'retrieval_results.json').write_text(json.dumps(res,indent=2),encoding='utf-8')
    # visual
    from PIL import Image
    sel=[0,1,2,3,4,5]
    rows=[]
    for i in sel:
        imgs=[(in_va[i])]
        for alpha in (0.5,1.0):
            o=outputs[alpha][i].cpu().permute(1,2,0).numpy(); imgs.append((o*255).astype(np.uint8))
        imgs.append(tg_va[i]); rows.append(np.concatenate(imgs,axis=1))
    Image.fromarray(np.concatenate(rows,axis=0)).save(OUT/'retrieval_compare.png')
    print('saved')
if __name__=='__main__': main()
