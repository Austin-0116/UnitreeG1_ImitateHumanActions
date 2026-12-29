from pathlib import Path
import numpy as np,h5py,cv2
file=next(Path('demo_data/input_megasam').glob('*P01_xiadun*.h5'))
with h5py.File(file) as f:
    g=f['monst3r_ga_output']
    assert sorted(g)==[f'{i:05d}' for i in range(1,330)]
    normals=[]
    poses=[]
    distances=[]
    for frame in g.values():
        z=frame['depths'][()]
        pts=frame['pts3d'][()]
        cam=frame['cam2world'][()]
        assert all(np.isfinite(t).all() for t in (z,pts,cam,frame['intrinsic'][()])) and z.min()>0
        poses.append(cam)
        mask=cv2.dilate(frame['dynamic_msk'][()].astype('uint8'),np.ones((15,15),np.uint8))
        points=pts[400:,10:-10][mask[400:,10:-10]==0].astype(float)
        good=points
        for _ in range(3):
            center=good.mean(0)
            normal=np.linalg.eigh(np.cov(good.T))[1][:,0]
            if normal[1]<0: normal=-normal
            error=abs((points-center)@normal)
            good=points[error<=np.quantile(error,.85)]
        normals.append(normal)
        distances.append(abs(center@normal))
    ref=np.mean(normals,0)
    ref/=np.linalg.norm(ref)
    np.save(Path(__file__).with_name('normal.npy'),ref)
    print(len(g),ref,'angles',np.percentile(np.rad2deg(np.arccos(np.clip(normals@ref,-1,1))),[50,95,100]),'cv',np.std(distances)/np.mean(distances))
