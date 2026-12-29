from pathlib import Path
import numpy as np,h5py,xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
import sys,json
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

model=ET.parse('demo_data/g1_joint_analysis/g1_29dof_anneal_23dof_foot.urdf')
with h5py.File(path) as f:
    q=dict(zip(f.attrs['joint_names'],f['joints'][:].T))
    transforms={'pelvis':(f['root_pos'][:],Rotation.from_quat(f['root_quat'][:]).as_matrix())}
def vector(node,k):
    if node is None:return np.zeros(3)
    return np.fromstring(node.get(k,'0 0 0'),sep=' ')
for j in model.findall('joint'):
    parent=j.find('parent').get('link')
    pos,rot=transforms[parent]
    origin=j.find('origin')
    p=pos+rot@vector(origin,'xyz')
    r=rot@Rotation.from_euler('xyz',vector(origin,'rpy')).as_matrix()
    if j.get('name') in q:
        r=r@Rotation.from_rotvec(q[j.get('name')][:,None]*vector(j.find('axis'),'xyz')).as_matrix()
    transforms[j.find('child').get('link')]=p,r
total=0
centre=0
for link in model.findall('link'):
    inertial=link.find('inertial')
    if inertial is None:continue
    mass=float(inertial.find('mass').get('value'))
    pos,rot=transforms[link.get('name')]
    centre+=mass*(pos+rot@vector(inertial.find('origin'),'xyz'))
    total+=mass
centre/=total
corners=np.array([[x,y,-.035] for x in [-.05,.12] for y in [-.025,.025]])
feet=[]
for side in ['left','right']:
    pos,rot=transforms[side+'_ankle_roll_link']
    feet.append(pos[:,None]+corners@rot.transpose(0,2,1))
feet=np.concatenate(feet,axis=1)
margin=[]
# Non-stepping clips use the intended two-foot stance. Step clips use estimated support only.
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
