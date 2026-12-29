import torch
from vimo.models.hmr_vimo import TrackDataset,default_collate

def use_cache(model):
    original=model.inference_chunk
    backbone=model.backbone
    forward=backbone.forward
    def chunk(imgfiles,boxes,img_focal,img_center,device='cuda'):
        db=TrackDataset(imgfiles,boxes,img_focal=img_focal,img_center=img_center,normalization=True,dilate=1.2)
        features=[]
        inputs=[]
        pos=0
        offset=0
        def cached(images):
            nonlocal pos,offset
            if pos+16>len(features):
                start=offset+len(features)
                end=min(start+16,len(db))
                batch=default_collate([db[i] for i in range(start,end)])['img'].to(device)[:,:,:,32:-32]
                inputs.extend(batch.unbind())
                features.extend(forward(batch).unbind())
            if not torch.equal(images,torch.stack(inputs[pos:pos+16])):
                raise ValueError('window mismatch')
            result=torch.stack(features[pos:pos+16])
            pos+=1
            if pos==16:
                del features[:16],inputs[:16]
                pos=0
                offset+=16
            return result
        backbone.forward=cached
        try:
            return original(imgfiles,boxes,img_focal,img_center,device)
        finally:
            backbone.forward=forward
    model.inference_chunk=chunk
