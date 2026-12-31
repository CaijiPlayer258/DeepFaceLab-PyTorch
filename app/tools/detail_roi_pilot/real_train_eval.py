# -*- coding: utf-8 -*-
import json, time, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
ROOT=Path(r'D:\MyProject\DeepFaceLab-PyTorch-4.1')
sys.path.insert(0, str(ROOT/'app'/'tools'/'detail_roi_pilot'))
import train_eval as te
te.DATA = ROOT/'workspace/experiments/real_roi_detail/data'
OUT = ROOT/'workspace/experiments/real_roi_detail'
def main():
    device=torch.device('cuda')
    tr=te.DS('train',True); va=te.DS('val',False)
    val_loader=torch.utils.data.DataLoader(va,batch_size=32,shuffle=False,num_workers=0)
    res={'steps':5000,'train_samples':len(tr),'val_samples':len(va)}
    models={}
    for name,kind,style in [('base64','base64',False),('roi2x','roi2x',False),('roi2x_style','roi2x',True)]:
        m,ev=te.train_one(name,kind,style,tr,val_loader,device,5000,16)
        res[name]=ev; models[name]=m
    torch.save({k:v.state_dict() for k,v in models.items()}, OUT/'real_pilot_models.pt')
    # metrics on real val: l1, psnr, sharpness
    def sharp64(t):
        g=t.mean(1,keepdim=True)
        k=torch.tensor([[0,1,0],[1,-4,1],[0,1,0]],dtype=t.dtype,device=t.device).view(1,1,3,3)
        return F.conv2d(g,k,padding=1).abs().mean().item()
    stats={}
    with torch.no_grad():
        for name,m in models.items():
            m.eval(); l1s=[];ps=[];sh=[]
            for i in range(len(va)):
                x,y64,y128=va[i]; xt=x[None].to(device); y=m(xt)
                out=y if name=='base64' else F.interpolate(y,size=(64,64),mode='area')
                out=out.clamp(0,1); l1s.append((out-y64[None].to(device)).abs().mean().item()); ps.append(te.psnr(out,y64[None].to(device))); sh.append(sharp64(out))
            stats[name]={'l1':float(np.mean(l1s)),'psnr':float(np.mean(ps)),'sharp':float(np.mean(sh))}
        sh_t=[]
        for i in range(len(va)):
            _,y64,_=va[i]; sh_t.append(sharp64(y64[None].to(device)))
        stats['target']={'sharp':float(np.mean(sh_t))}
    res['stats']=stats
    print(json.dumps(stats,indent=2),flush=True)
    (OUT/'real_results.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8')
    # visual grid
    sel=[0,1,2,150,151,152]
    rows=[]
    with torch.no_grad():
        for i in sel:
            x=va[i][0][None].to(device)
            imgs=[(va[i][0].permute(1,2,0).numpy()*255).astype(np.uint8)]
            for name in ['base64','roi2x','roi2x_style']:
                y=models[name](x)
                o=y if name=='base64' else F.interpolate(y,size=(64,64),mode='area')
                imgs.append((o[0].clamp(0,1).cpu().permute(1,2,0).numpy()*255).astype(np.uint8))
            imgs.append(va[i][1].permute(1,2,0).numpy().astype(np.uint8))
            rows.append(np.concatenate(imgs,axis=1))
    from PIL import Image
    grid=np.concatenate(rows,axis=0); grid=cv2.resize(grid,(grid.shape[1]*2,grid.shape[0]*2),interpolation=cv2.INTER_NEAREST) if False else grid
    Image.fromarray(grid).save(OUT/'real_compare.png')
    print('saved',OUT/'real_compare.png')
import cv2
if __name__=='__main__': main()
