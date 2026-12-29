from pathlib import Path
import numpy as np,h5py,xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
base=Path(__file__).parent
model=ET.parse('demo_data/g1_joint_analysis/g1_29dof_anneal_23dof_foot.urdf')
with h5py.File(base/'P01-xiadun-G1.h5') as f:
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
for c,pts in zip(centre,feet):
    eq=ConvexHull(pts[:,:2]).equations
    margin.append(-np.max(eq[:,:2]@c[:2]+eq[:,2]))
print(total,np.percentile(margin,[0,5,50,95,100]),sum(np.array(margin)<0),np.percentile(feet[:,:,2],[0,5,50,95,100]))
np.savetxt(base/'balance.csv',np.c_[centre,margin,feet[:,:,2].min(1),feet[:,:,2].max(1)],delimiter=',',header='com_x,com_y,com_z,margin_m,lowest_m,highest_m')
