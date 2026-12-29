import cv2,h5py,numpy as np,json
from pathlib import Path
root=Path(__file__).parent
def measure(folder,edge):
    results=[]
    depths=[]
    masks=[]
    poses=[]
    with h5py.File(next(folder.glob('*.h5'))) as f:
        frames=f['monst3r_ga_output']
        assert sorted(frames)==[f'{i:05d}' for i in range(61,85)]
        for name,g in frames.items():
            k=g['intrinsic'][()]
            affine=np.vstack([g['affine_matrix'][()],[0,0,1]])
            affine[0,2]-=edge*3.75
            original=affine@k
            crop=np.s_[:,edge:edge+288]
            z=g['depths'][()][crop]
            mask=g['dynamic_msk'][()][crop].astype('uint8')
            pts=g['pts3d'][()][crop]
            pose=g['cam2world'][()]
            assert all(np.isfinite(a).all() for a in (z,pts,pose,original)) and z.min()>0
            assert z.shape==(512,288)
            background=cv2.dilate(mask,np.ones((15,15),np.uint8))==0
            ground=background.copy()
            ground[:400]=False
            ground[:, :10]=ground[:,278:]=False
            points=pts[ground].astype(float)
            good=points
            for _ in range(3):
                center=good.mean(0)
                normal=np.linalg.eigh(np.cov(good.T))[1][:,0]
                if normal[1]<0:normal=-normal
                error=abs((points-center)@normal)
                good=points[error<=np.quantile(error,.85)]
            distance=abs(center@normal)
            results.append([*normal,distance,np.median(error)/distance])
            poses.append(pose)
            depths.append(z)
            masks.append(background)
    a=np.array(results)
    ref=a[:,:3].mean(0)
    ref/=np.linalg.norm(ref)
    poses=np.array(poses)
    angles=np.degrees(np.arccos(np.clip(a[:,:3]@ref,-1,1)))
    print(folder.name,original)
    print('angle_max_deg, height_cv_pct, median_residual_pct, camera_drift_max',angles.max(),100*a[:,3].std()/a[:,3].mean(),100*np.median(a[:,4]),np.linalg.norm(poses[:,:3,3]-poses[0,:3,3],axis=1).max())
    return np.array(depths),np.array(masks)
raw,valid=measure(root.parent,0)
if list(root.glob('*.h5')):
    pad,other=measure(root,32)
    common=(valid&other).all(0)
    for data in (raw,pad):
        bg=data[:,common]
        print('static background median CV %',100*np.median(bg.std(0)/bg.mean(0)))
    ratio=np.median(raw[:,common]/pad[:,common])
    print('scale ratio, median relative change %',ratio,100*np.median(abs(pad*ratio/raw-1)))
