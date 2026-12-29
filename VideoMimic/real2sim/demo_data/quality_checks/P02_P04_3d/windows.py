import torch,cv2
from vimo.models.hmr_vimo import TrackDataset,default_collate
from concurrent.futures import ThreadPoolExecutor

def use_cache(model):
    cv2.setNumThreads(1)
    backbone=model.backbone
    forward=backbone.forward
    @torch.no_grad()
    def chunk(imgfiles,boxes,img_focal,img_center,device='cuda'):
        db=TrackDataset(imgfiles,boxes,img_focal=img_focal,img_center=img_center,normalization=True,dilate=1.2)
        results={k:[] for k in ('pred_cam','pred_pose','pred_shape','pred_rotmat','trans_full')}
        pending=[]
        features=[]
        with ThreadPoolExecutor(max_workers=4) as pool:
            for start in range(0,len(db),16):
                items=list(pool.map(db.__getitem__,range(start,min(start+16,len(db)))))
                batch={k:v.to(device) for k,v in default_collate(items).items()}
                with torch.autocast('cuda'):
                    feats=forward(batch['img'][:,:,:,32:-32])
                for j,feat in enumerate(feats):
                    pending.append({k:v[j] for k,v in batch.items()})
                    features.append(feat)
                    if len(pending)<16: continue
                    backbone.forward=lambda images:torch.stack(features)
                    try:
                        out,_=model.forward(default_collate(pending))
                    finally:
                        backbone.forward=forward
                    first=0 if start+j==15 else 8
                    last=16 if start+j==len(db)-1 else 9
                    for k in results: results[k].append(out[k][first:last].cpu())
                    pending.pop(0)
                    features.pop(0)
                if start%128==0: print('frames',start+len(items),len(db),flush=True)
        output={k:torch.cat(v) for k,v in results.items()}
        output['pred_trans']=output.pop('trans_full')
        return dict(output,img_focal=img_focal,img_center=img_center)
    model.inference_chunk=chunk
