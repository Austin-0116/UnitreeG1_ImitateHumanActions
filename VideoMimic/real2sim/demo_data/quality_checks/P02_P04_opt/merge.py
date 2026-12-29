from pathlib import Path
import sys,h5py,numpy as np,json,torch,smplx
q=Path(__file__).parent
name=sys.argv[1]
folder=q/name
src=next((folder/'input').glob('*'+name+'_*.h5'))
ref=np.load(q.parent/'P02_P04_3d'/name/'projection.npz')
n=len(ref['frames'])
params={}
weights=np.zeros(n)
scales=[]
for start in range(0,n,320):
    if n-start<=32: break
    part=np.load(folder/f'part_{start}.npz')
    idx=part['frames']-1
    scales.append(float(part['scale']))
    w=np.ones(len(idx))
    if start: w[:32]=np.linspace(0,1,34)[1:-1]
    if idx[-1]<n-1: w[-32:]=np.linspace(1,0,34)[1:-1]
    weights[idx]+=w
    for key in ['global_orient','body_pose','root_transl','betas']:
        values=part[key]
        if key not in params: params[key]=np.zeros((n,*values.shape[1:]))
        params[key][idx]+=values*w.reshape((-1,)+(1,)*(values.ndim-1))
assert np.allclose(weights,1)
for key in ['global_orient','body_pose']:
    u,_,v=np.linalg.svd(params[key])
    params[key]=u@v
    assert np.min(np.linalg.det(params[key]))>.9999
params={k:v.astype('f') for k,v in params.items()}
model=smplx.SMPL('assets/body_models/smpl/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl',gender='neutral')
xyz=[]
with torch.no_grad():
    for i in range(0,n,64):
        output=model(**{k:torch.from_numpy(v[i:i+64]) for k,v in params.items() if k!='root_transl'},pose2rot=False)
        joints=output.joints.numpy()
        xyz.append(joints-joints[:,:1]+params['root_transl'][i:i+64])
xyz=np.concatenate(xyz)
assert np.isfinite(xyz).all() and xyz[:,:,2].min()>0
with h5py.File(src) as f:
    g=f['monst3r_ga_output']
    K=g['00001/intrinsic'][()]
    assert len(g)==n
pix=xyz[:,[16,17,18,19,20,21,1,2,4,5,7,8]]@K.T
uv=pix[:,:,:2]/pix[:,:,2:]*3.75
errors=np.linalg.norm(uv-ref['vitpose'][:,:,:2],axis=-1)
valid=ref['valid']
steps=np.linalg.norm(np.diff(xyz[:,0],axis=0),axis=1)
stats=dict(frames=n,points=int(valid.sum()),before=float(ref['errors'][valid].mean()),after=float(errors[valid].mean()),p95=float(np.percentile(errors[valid],95)),scales=scales,join_steps=[float(steps[i+15]) for i in range(320,n-32,320)],max_step=float(steps.max()),max_frame=int(steps.argmax()+2))
assert np.isfinite(stats['after']) and np.isfinite(stats['before'])
assert np.allclose(params['betas'],json.loads((folder/'shape/known_betas.json').read_text())['optimized_shape'],atol=1e-4)
print(stats)
np.savez(folder/'check.npz',uv=uv,xyz=xyz,errors=errors,valid=valid)
scale=np.median(scales)
dest=Path('demo_data/output_megahunter_human_and_points')/('megahunter_'+src.name)
tmp=folder/'writing.h5'
with h5py.File(src) as f,h5py.File(tmp,'w') as out:
    out.attrs['/person_frame_info_list/1']=np.array([[f'{i:05d}'] for i in range(1,n+1)],dtype='S5')
    out.create_group('person_frame_info_list')
    human=out.create_group('our_pred_humans_smplx_params/1')
    for k,v in params.items():human[k]=v
    world=out.create_group('our_pred_world_cameras_and_structure')
    for key,frame in f['monst3r_ga_output'].items():
        item=world.create_group(key)
        for k,v in frame.items():
            a=v[()]
            if k in ('pts3d','depths'): a*=scale
            if a.ndim>=2 and a.size>1024:
                item.create_dataset(k,data=a,compression='lzf',shuffle=True)
            else: item[k]=a
with h5py.File(tmp) as f:
    assert len(f['our_pred_world_cameras_and_structure'])==n
    assert len(f['our_pred_humans_smplx_params/1/body_pose'])==n
tmp.replace(dest)
(folder/'stats.json').write_text(json.dumps(stats,indent=2))
