from pathlib import Path
base=Path(__file__).parent
src=base.parent/'P01_g1/support'
s=(src/'balance.py').read_text()
s=s.replace('base=Path(__file__).parent',"""import sys,json
sys.path.insert(0,str(Path('demo_data/g1_replay').resolve()))
from motion import read
base=Path(__file__).parent/sys.argv[1]
path=base/'retarget_poses_g1.h5'
fps,angles=read(path)
info=json.loads((base/'ground.json').read_text())
assert len(angles)==info['n'] and abs(fps-info['fps'])<1e-6
csvdata=np.loadtxt(base/'angles.csv',delimiter=',',skiprows=1)
assert np.allclose(csvdata[:,24:],angles)
with h5py.File(path) as file:
    lo,hi,vel=file['limits'][:].T
    assert (angles>=lo-1e-8).all() and (angles<=hi+1e-8).all()
    assert (abs(np.diff(angles,axis=0))*fps<=np.minimum(vel,6)+1e-8).all()
    assert np.allclose(csvdata[:,1:24],file['raw_joints'][:])
    contact=np.stack([file['contacts/'+side+'_foot'][:] for side in ['left','right']],1)
with h5py.File(base/'gravity_calibrated_keypoints.h5') as file:
    xyz=file['joints/1'][:]
    assert len(xyz)==len(angles) and np.isfinite(xyz).all()
    assert np.allclose(np.linalg.det(file['root_orient/1'][:]),1,atol=1e-4)
""").replace("base/'P01-xiadun-G1.h5'","path")
s=s[:s.index('for c,pts in zip')]+"""# Non-stepping clips use the intended two-foot stance. Step clips use estimated support only.
for c,pts,mask in zip(centre,feet,contact):
    if base.name.endswith('_tabu'):
        pts=pts[np.repeat(mask,4)]
    if not len(pts):
        margin.append(np.nan)
        continue
    eq=ConvexHull(pts[:,:2]).equations
    margin.append(-np.max(eq[:,:2]@c[:2]+eq[:,2]))
margin=np.array(margin)
np.savetxt(base/'balance.csv',np.c_[centre,margin,feet[:,:,2].min(1),feet[:,:,2].max(1)],delimiter=',',header='com_x,com_y,com_z,margin_m,lowest_m,highest_m')
def direction(a):
    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-8)
def error(a,b):
    return np.degrees(np.arccos((direction(a)*direction(b)).sum(1).clip(-1,1)))
def link(k):return transforms[k+'_link'][0]
wrist=[]
arm=[]
for i,side in enumerate(['left','right']):
    shoulder=link(side+'_shoulder_pitch')
    elbow=link(side+'_elbow')
    hand=link(side+'_wrist_yaw')
    upper=xyz[:,18+i]-xyz[:,16+i]
    lower=xyz[:,20+i]-xyz[:,18+i]
    goal=direction(upper)*np.linalg.norm(elbow-shoulder,axis=1,keepdims=True)+direction(lower)*np.linalg.norm(hand-elbow,axis=1,keepdims=True)
    wrist.append(np.linalg.norm(hand-shoulder-goal,axis=1)*1000)
    arm.extend([error(elbow-shoulder,upper),error(hand-elbow,lower)])
shoulders=link('left_shoulder_pitch')-link('right_shoulder_pitch')
def yaw(v):return np.degrees(np.unwrap(np.arctan2(v[:,1],v[:,0])))
human=yaw(xyz[:,16]-xyz[:,17])
robot=yaw(shoulders)
diff=abs((human-robot+180)%360-180)
s=json.loads((base/'stats.json').read_text())
check=dict(outside=int((margin<0).sum()),margin_mm=float(np.nanmin(margin)*1000),min_z_mm=float(feet[:,:,2].min()*1000),wrist_mm=float(np.mean(wrist)),wrist95_mm=float(np.percentile(wrist,95)),arm_mean=float(np.mean(arm)),arm95=float(np.percentile(arm,95)),human_turn=float(np.ptp(human)),robot_turn=float(np.ptp(robot)),yaw_mae=float(diff.mean()))
(base/'audit.json').write_text(json.dumps(check,indent=2))
print(base.name,*[round(x,2) for x in check.values()])
"""
(base/'audit.py').write_text(s)
