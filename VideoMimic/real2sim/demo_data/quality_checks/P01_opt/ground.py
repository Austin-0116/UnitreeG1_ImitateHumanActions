from pathlib import Path
import numpy as np,h5py,torch,smplx,json,sys
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path.cwd()))
from utilities.joint_names import SMPL_45_KEYPOINTS
q=Path(__file__).parent
dest=q/'ground'
dest.mkdir(exist_ok=True)
ref=np.load(q.parent/'P01_vimo/xiadun/projection.npz')
data=np.load(q/'full/check.npz')
n=np.load(q/'normal.npy')
z=-n
x=np.cross([0,0,1],z)
x/=np.linalg.norm(x)
R=np.stack([x,np.cross(z,x),z])
assert np.isclose(np.linalg.det(R),1)
xyz=data['xyz']@R.T
contact=np.loadtxt(q.parent/'P01_bstro/xiadun.csv',delimiter=',',skiprows=1)[:,1:3].astype(bool)
tracking=np.loadtxt(q/'shoes.csv',delimiter=',')
for side,start in enumerate([4,1]):
    dx,dy,corr=tracking[:,start:start+3].T
    contact[:,side]|=(np.hypot(dx,dy)<6)&(corr>.65)
assert contact[196:204,1].all()
foot=xyz[:,10:12]
anchor=np.array([np.median(foot[contact[:,k],k],axis=0) for k in range(2)])
delta=anchor-foot
weights=contact.astype(float)
offset=(delta*weights[:,:,None]).sum(1)/np.maximum(weights.sum(1,keepdims=True),1)
offset[:,2]=0
offset=gaussian_filter1d(offset,1,axis=0)
source=next((q/'full').glob('*.h5'))
with h5py.File(source) as f:
    p=f['our_pred_humans_smplx_params/1']
    root=p['global_orient'][()]
    model=smplx.SMPL('assets/body_models/smpl/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl',gender='neutral')
    with torch.no_grad():
        result=model(**{k:torch.tensor(p[k][()]).float() for k in ['body_pose','global_orient','betas']},pose2rot=False)
    verts=(result.vertices.numpy()-result.joints.numpy()[:,:1]+p['root_transl'][()])@R.T
    floor=np.median(verts[:,:,2].min(1))
    world=f['our_pred_world_cameras_and_structure']
    cams=np.stack([g['cam2world'][()] for g in world.values()])
    k=world['00001/intrinsic'][()]
def stats(joints):
    foot=joints[:,10:12,:2]
    steps=np.linalg.norm(np.diff(foot,axis=0),axis=-1)
    both=contact[1:]&contact[:-1]
    cam=(joints@R-cams[:,None,:3,3])@cams[:,:3,:3]
    pix=cam[:,[16,17,18,19,20,21,1,2,4,5,7,8]]@k.T
    uv=pix[:,:,:2]/pix[:,:,2:]*3.75
    errors=np.linalg.norm(uv-ref['vitpose'][:,:,:2],axis=2)
    return [float(errors[ref['valid']].mean()),*[np.percentile(steps[both[:,i],i]*1000,[50,95]).tolist() for i in range(2)]]
print('original',stats(xyz))
for scale in [.25,.5,.75,1.]:
    print(scale,stats(xyz+offset[:,None]*scale))
print('floor',floor,'contacts',contact.sum(0))
adjust=offset*.75
adjust[:,2]=-floor
aligned=xyz+adjust[:,None]
with h5py.File(dest/'gravity_calibrated_keypoints.h5','w') as out:
    out['joints/1']=aligned.astype('f')
    out['root_orient/1']=(R@root).astype('f')
    out['world_rotation']=R.astype('f')
    out.attrs['/joint_names']=SMPL_45_KEYPOINTS
np.savez(dest/'correction.npz',rotation=R,translation=adjust,contact=contact,frames=data['frames'])
with h5py.File(source) as f,h5py.File(dest/'gravity_calibrated_megahunter.h5','w') as out:
    for key,value in f.attrs.items(): out.attrs[key]=value
    f.copy('person_frame_info_list',out)
    f.copy('our_pred_humans_smplx_params',out)
    human=out['our_pred_humans_smplx_params/1']
    human['global_orient'][...]=R@root
    human['root_transl'][...]=aligned[:,:1]
    world=out.create_group('our_pred_world_cameras_and_structure')
    for name,g in f['our_pred_world_cameras_and_structure'].items():
        frame=world.create_group(name)
        for key,v in g.items():
            a=v[()]
            if key=='cam2world':
                a[:3]=R@a[:3]
                a[2,3]-=floor
            if key=='pts3d':
                a=a@R.T
                a[:,:,2]-=floor
                a=a.astype('f')
            frame[key]=a
print('saved')
