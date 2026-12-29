from pathlib import Path
import sys,json,h5py,numpy as np,smplx,torch
from scipy.signal import find_peaks
folder=Path(sys.argv[1])
qa=Path(__file__).parent.parent
ref=np.load(qa/'P01_vimo/xiadun/projection.npz')
model=smplx.SMPL('assets/body_models/smpl/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl',gender='neutral',num_betas=10)
with h5py.File(next(folder.glob('*.h5'))) as f:
    frames=np.asarray(f.attrs['/person_frame_info_list/1']).astype(int).ravel()
    world=f['our_pred_world_cameras_and_structure']
    assert frames.tolist()==sorted(map(int,world))==list(range(frames[0],frames[-1]+1))
    p={k:torch.tensor(v[()]).float() for k,v in f['our_pred_humans_smplx_params/1'].items()}
    rot=torch.cat((p['global_orient'],p['body_pose']),1)
    assert torch.isfinite(rot).all() and (torch.linalg.det(rot)-1).abs().max()<.001
    assert (rot@rot.transpose(-1,-2)-torch.eye(3)).abs().max()<.001
    with torch.no_grad():
        xyz=model(body_pose=p['body_pose'],global_orient=p['global_orient'],betas=p['betas'],pose2rot=False).joints.numpy()
    xyz=xyz-xyz[:,:1]+p['root_transl'].numpy()
    def read(key):
        return np.stack([world[f'{i:05d}'][key][()] for i in frames])
    cam=read('cam2world')
    K=read('intrinsic')
    A=read('affine_matrix')
    camera=(xyz-cam[:,None,:3,3])@cam[:,:3,:3]
    assert np.isfinite(camera).all() and camera[:,:,2].min()>0
    pix=camera[:,[16,17,18,19,20,21,1,2,4,5,7,8]]@K.transpose(0,2,1)
    uv=(pix/pix[:,:,2:])@A.transpose(0,2,1)
idx=frames-1
valid=ref['valid'][idx]
errors=np.linalg.norm(uv-ref['vitpose'][idx,:,:2],axis=-1)
stats={'frames':len(idx),'points':int(valid.sum()),'fx':float(K[0,0,0]*A[0,0,0])}
for name,data in [('before',ref['errors'][idx]),('after',errors)]:
    stats[name]=[float(x) for x in (data[valid].mean(),np.median(data[valid]),np.percentile(data[valid],95))]
contacts=np.loadtxt(qa/'P01_bstro/xiadun.csv',delimiter=',',skiprows=1)[idx,1:3].astype(bool)
for k,side in enumerate(['left','right']):
    good=contacts[1:,k]&contacts[:-1,k]
    motion=np.linalg.norm(np.diff(xyz[:,10+k],axis=0),axis=-1)[good]
    stats[side+'_foot_step_world_units']=np.percentile(motion,[50,95]).tolist()
for name,points in [('vitpose',ref['vitpose'][idx,:,:2]),('optimized',uv)]:
    y=points[:,6:8,1].mean(1)
    stats[name+'_bottom_frames']=frames[find_peaks(y,distance=30,prominence=100)[0]].tolist()
np.savez(folder/'check.npz',frames=frames,uv=uv,xyz=xyz,errors=errors,valid=valid)
print(stats)
(folder/'check.json').write_text(json.dumps(stats,indent=2))
