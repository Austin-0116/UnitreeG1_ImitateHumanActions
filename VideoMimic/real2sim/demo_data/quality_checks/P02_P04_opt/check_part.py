from pathlib import Path
import numpy as np,sys,json,h5py,smplx,torch
base=Path(__file__).parent
name=sys.argv[1]
folder=base/name
part=np.load(folder/f'part_{sys.argv[2]}.npz')
idx=part['frames']-1
assert np.array_equal(idx,np.arange(idx.min(),idx.max()+1))
shape=json.loads((base/(name[:3]+'.json')).read_text())
assert np.allclose(part['betas'],shape['optimized_shape'],atol=1e-4)
ref=np.load(base.parent/'P02_P04_3d'/name/'projection.npz')
with h5py.File(next(folder.glob('*.h5'))) as f:
    K=f['monst3r_ga_output/00001/intrinsic'][()]
model=smplx.SMPL('assets/body_models/smpl/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl',gender='neutral')
with torch.no_grad():
    out=model(**{k:torch.from_numpy(part[k]).float() for k in ['body_pose','global_orient','betas']},pose2rot=False)
xyz=out.joints.numpy()
xyz=xyz-xyz[:,:1]+part['root_transl']
assert np.isfinite(xyz).all() and xyz[:,:,2].min()>0
p=xyz[:,[16,17,18,19,20,21,1,2,4,5,7,8]]@K.T
uv=p[:,:,:2]/p[:,:,2:]*3.75
err=np.linalg.norm(uv-ref['vitpose'][idx,:,:2],axis=2)
v=ref['valid'][idx]
print(name,idx.min()+1,idx.max()+1,shape['template_height'],v.sum(),ref['errors'][idx][v].mean(),err[v].mean())
