from pathlib import Path
from fractions import Fraction
import numpy as np,h5py,cv2,json,sys,subprocess
from scipy.ndimage import gaussian_filter1d,median_filter
sys.path.insert(0,str(Path.cwd()))
from utilities.joint_names import SMPL_45_KEYPOINTS
base=Path(__file__).parent
q=base.parent
def smooth(a,s):
    return gaussian_filter1d(a.astype(float),s,axis=0)
def plane(world):
    normals=[]
    for key in sorted(world)[::max(1,len(world)//45)]:
        f=world[key]
        mask=cv2.dilate(f['dynamic_msk'][()].astype('uint8'),np.ones((15,15),np.uint8))
        a=f['pts3d'][400::2,10:-10:2][mask[400::2,10:-10:2]==0].astype(float)
        if len(a)<300: continue
        b=a
        for _ in range(4):
            c=b.mean(0)
            v=np.linalg.eigh(np.cov(b.T))[1][:,0]
            err=abs((a-c)@v)
            b=a[err<=np.quantile(err,.75)]
        normals.append(v if v[1]>0 else -v)
    z=-np.median(normals,0)
    z/=np.linalg.norm(z)
    x=np.cross([0,0,1],z)
    x/=np.linalg.norm(x)
    return np.stack([x,np.cross(z,x),z]),np.degrees(np.arccos(np.clip(-np.array(normals)@z,-1,1)))
def process(seq):
    person,action=seq.split('_')
    folder=base/seq
    folder.mkdir(exist_ok=True)
    first=person=='P01'
    src=q/'P01_long'/action if first else q/'P02_P04_opt'/seq
    ref=q/'P01_vimo'/action if first else q/'P02_P04_3d'/seq
    obs=np.load(ref/'projection.npz')
    data=np.load(src/'check.npz')
    xyz=data['xyz']
    n=len(xyz)
    video=Path('demo_data/videos')/('' if first else person)/(seq+'.mp4')
    rate=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=avg_frame_rate','-of','csv=p=0',video]).decode().splitlines()[0].strip(',')
    fps=float(Fraction(rate))
    source=next(Path('demo_data/output_megahunter_human_and_points').glob('*_'+seq+'_*.h5'))
    with h5py.File(source) as f:
        world=f['our_pred_world_cameras_and_structure']
        R,angles=plane(world)
        K=world['00001/intrinsic'][()]
        root=f['our_pred_humans_smplx_params/1/global_orient'][()]
        assert len(world)==n and np.allclose(world['00001/cam2world'][()],np.eye(4))
    raw=np.loadtxt(q/'P01_bstro'/(action+'.csv') if first else ref.with_suffix('.csv'),delimiter=',',skiprows=1)
    assert np.array_equal(raw[:,0],np.arange(1,n+1))
    contact=raw[:,1:3].astype(bool)
    candidate=src.parent/(seq+'_contact.npz')
    if candidate.exists():contact|=np.load(candidate)['stationary_candidate']
    joints=xyz@R.T
    feet=joints[:,7:9]
    # Relative ankle height distinguishes the swing leg from planted feet.
    height=smooth(feet[:,:,2],1.2)
    lift=height-height.min(1,keepdims=True)
    contact&=lift<.065
    if action=='tabu':
        contact&=lift<.042
        for i in range(2):
            contact[:,i]|=(lift[:,1-i]>.07)
    contact=median_filter(contact.astype(int),(3,1)).astype(bool)
    floorpoints=np.stack([joints[:,29:32,2].min(1),joints[:,32:35,2].min(1)],1)
    floor=np.median(floorpoints[contact])
    w=contact.astype(float)
    anchor=smooth(feet*w[:,:,None],12)/np.maximum(smooth(w,12)[:,:,None],1e-6)
    delta=((anchor-feet)*w[:,:,None]).sum(1)/np.maximum(w.sum(1,keepdims=True),1)
    delta[:,2]=0
    delta=smooth(delta,1.3)
    delta*=np.minimum(1,.045/np.maximum(np.linalg.norm(delta,axis=1,keepdims=True),1e-8))
    valid=obs['valid']
    def metrics(j):
        pix=(j[:,[16,17,18,19,20,21,1,2,4,5,7,8]]@R)@K.T
        err=np.linalg.norm(pix[:,:,:2]/pix[:,:,2:]*3.75-obs['vitpose'][:,:,:2],axis=2)
        steps=np.linalg.norm(np.diff(j[:,7:9,:2],axis=0),axis=2)[contact[1:]&contact[:-1]]
        return float(err[valid].mean()),float(np.mean(steps)*1000)
    before,step=metrics(joints)
    for factor in [.75,.5,.25,0.]:
        after,newstep=metrics(joints+factor*delta[:,None])
        if after<=before+1 and newstep<=step+1e-6:break
    offset=delta*factor
    offset[:,2]=-floor
    corrected=joints+offset[:,None]
    assert np.isfinite(corrected).all() and abs(before-data['errors'][valid].mean())<.01
    with h5py.File(folder/'gravity_calibrated_keypoints.h5','w') as out:
        out['joints/1']=corrected.astype('f')
        out['root_orient/1']=(R@root).astype('f')
        out['world_rotation']=R
        out.attrs['/joint_names']=SMPL_45_KEYPOINTS
        out.attrs['fps']=fps
    np.savez(folder/'correction.npz',frames=raw[:,0],rotation=R,translation=offset,contact=contact,original=raw[:,1:3])
    info=dict(seq=seq,n=n,fps=fps,normal=R[2].tolist(),dispersion=float(np.median(angles)),floor=float(floor),before=before,after=after,step=step,newstep=newstep,factor=factor,unknown=int((~contact.any(1)).sum()),single=int((contact.sum(1)==1).sum()))
    (folder/'ground.json').write_text(json.dumps(info,indent=2))
    print(seq,np.round(R[2],2),np.round([np.median(angles),before,after,step,newstep],2),info['unknown'],info['single'])
for seq in sys.argv[1:]:process(seq)
