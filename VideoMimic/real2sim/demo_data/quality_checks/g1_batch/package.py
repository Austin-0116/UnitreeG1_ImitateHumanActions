from pathlib import Path
import numpy as np,h5py,sys,json,zipfile,csv,os
sys.path.insert(0,str(Path('demo_data/g1_replay').resolve()))
from motion import read
base=Path(__file__).parent
root=Path('demo_data/retarget')
seqs=sorted((base/'list').read_text().split()+['P01_xiadun'])
rows=[]
with zipfile.ZipFile(base/'G1-21.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for name in seqs:
        path=base/name
        old=name=='P01_xiadun'
        if old:
            path=base.parent/'P01_g1/support'
            ground=base.parent/'P01_opt/ground'
            files={'retarget_poses_g1.h5':path/'P01-xiadun-G1.h5','angles.csv':path/'P01-G1-angles.csv','curves.png':path/'P01-G1-curves.png','balance.csv':path/'balance.csv','stats.json':path/'stats.json','gravity_calibrated_keypoints.h5':ground/'gravity_calibrated_keypoints.h5','correction.npz':ground/'correction.npz'}
            meta=dict(before=18.65,after=19.55)
        else:
            files={key:path/key for key in ['retarget_poses_g1.h5','angles.csv','curves.png','balance.csv','stats.json','gravity_calibrated_keypoints.h5','correction.npz','ground.json','audit.json']}
            meta=json.loads((path/'ground.json').read_text())
        fps,a=read(files['retarget_poses_g1.h5'])
        with h5py.File(files['retarget_poses_g1.h5']) as f:
            lo,hi,speed=f['limits'][:].T
            raw=f['raw_joints'][:]
            cap=f['speed_cap'][:]
            assert np.allclose(f['joints'][:],a)
            assert np.isfinite(raw).all() and np.allclose(np.clip(f['limited_joints'][:],lo,hi),f['limited_joints'][:])
        n=len(a)
        assert n==len(list((Path('demo_data/input_images')/name/'cam01').glob('*.jpg')))
        velocity=abs(np.diff(a,axis=0))*fps
        assert (velocity<=cap+1e-8).all() and (a>=lo-1e-8).all() and (a<=hi+1e-8).all()
        bal=np.loadtxt(files['balance.csv'],delimiter=',')
        assert len(bal)==n and np.isfinite(bal).all()
        stats=json.loads(files['stats.json'].read_text())
        contact=np.load(files['correction.npz'])['contact']
        missing=np.flatnonzero(~contact.any(1))+1
        rows.append([name,n,fps,meta['before'],meta['after'],len(missing),' '.join(map(str,missing)),int(((raw<lo)|(raw>hi)).sum()),0,abs(np.diff(raw,axis=0)).max()*fps,velocity.max(),0,stats['torso_deg'],np.mean([stats[k] for k in ['upper0','upper1','fore0','fore1']]),bal[:,3].min()*1000,int((bal[:,3]<0).sum())])
        dest=root/name
        dest.mkdir(exist_ok=True)
        for k,v in files.items():
            link=dest/k
            if not link.exists():link.symlink_to(os.path.relpath(v,dest))
            assert link.samefile(v)
            z.write(v,name+'/'+k)
    with (base/'G1-21.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['sequence','frames','fps','before_ground_px','after_ground_px','unknown_frames','unknown_ids_1based','raw_limit_samples','final_limit_samples','raw_max_rad_s','final_max_rad_s','final_speed_violations','torso_mean_deg','arm_mean_deg','min_static_margin_mm','outside_frames'])
        writer.writerows(rows)
    z.write(base/'G1-21.csv','G1-21.csv')
assert len(rows)==21 and sum(r[1] for r in rows)==19699
for k in [3,4,12,13]:print(k,np.average([r[k] for r in rows],weights=[r[1] for r in rows]))
print('outside',sum(r[-1] for r in rows),'min',min(r[-2] for r in rows),'raw',sum(r[7] for r in rows),'speed',max(r[9] for r in rows))
print([(r[0],r[6]) for r in rows if r[5]])
