from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np,torch,h5py,json,csv
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)
import sys
seq=sys.argv[1]
action=seq.split('_')[1]
base=Path(__file__).parent/seq
data=Path('demo_data/g1_joint_analysis')
names=json.loads((data/'vm_order.json').read_text())
robot=ET.parse(data/'g1_29dof_anneal_23dof_foot.urdf')
nodes={j.get('name'):j for j in robot.findall('joint')}
assert set(names)=={k for k,j in nodes.items() if j.get('type')=='revolute'}
limits=np.array([[float(nodes[k].find('limit').get(p)) for p in ('lower','upper','velocity')] for k in names])
low,high,speed=limits.T
ground=base
with h5py.File(ground/'gravity_calibrated_keypoints.h5') as f:
    fps=f.attrs['fps']
    xyz=torch.tensor(f['joints/1'][()],dtype=torch.float64)
    root=f['root_orient/1'][:,0]@np.eye(3)[:,[2,0,1]]
n=len(xyz)
contacts=np.load(ground/'correction.npz')['contact']
stepping=action=='tabu'
scale=.62/np.median(np.linalg.norm((xyz[:,1:3]-xyz[:,4:6]).numpy(),axis=2)+np.linalg.norm((xyz[:,4:6]-xyz[:,7:9]).numpy(),axis=2))
stance=np.array([.215,0.,0.])
difference=(xyz[:,7]-xyz[:,8]).numpy()
if stepping:
    swing=gaussian_filter1d(difference*scale,1.1,axis=0)
    swing[:,0]=np.clip(.215+swing[:,0]-np.median(swing[:,0]),.16,.28)
    swing[:,2]=np.sign(swing[:,2])*np.maximum(abs(swing[:,2])-.025,0)
    swing[contacts.all(1),2]=0
    stance=swing
foot_goal=torch.tensor(stance)
if stepping:
    # Lock the support anchor during single support. Blend the foot separation
    # back to neutral in double support.
    stance[:,1]*=np.clip(abs(stance[:,2])/.08,0,1)
support=torch.tensor(contacts.astype(float)) if stepping else torch.ones((n,2))
def unit(v):
    return torch.nn.functional.normalize(v,dim=-1)
def vector(j,key):
    return np.fromstring(j.get(key),sep=' ')
def make_joint(name):
    j=nodes[name]
    origin=j.find('origin')
    offset=torch.tensor(vector(origin,'xyz'))
    orient=torch.tensor(Rotation.from_euler('xyz',vector(origin,'rpy')).as_matrix())
    axis=vector(j.find('axis'),'xyz')
    skew=torch.tensor(np.cross(np.eye(3),axis))
    return offset,orient,skew,skew@skew
chain=[make_joint(k) for k in names]
forearms=[]
for side in ['left','right']:
    offsets=[vector(nodes[side+'_wrist_'+axis+'_joint'].find('origin'),'xyz') for axis in ['roll','pitch','yaw']]
    forearms.append(torch.tensor(np.sum(offsets,axis=0)))
def forward(angles,rotation):
    positions=[]
    rotations=[]
    for i,(offset,orient,skew,square) in enumerate(chain):
        parent={0:-1,6:-1,12:-1,15:14,19:14}.get(i,i-1)
        pos,rot=(0,rotation) if parent<0 else (positions[parent],rotations[parent])
        positions.append(pos+rot@offset)
        a=angles[:,i,None,None]
        rotations.append(rot@orient@(torch.eye(3)+torch.sin(a)*skew+(1-torch.cos(a))*square))
    return positions,rotations
def mass_offsets():
    # Reduce each fixed subtree to its mass and first moment in the movable link frame.
    frames={'pelvis':(-1,np.zeros(3),np.eye(3))}
    for j in robot.findall('joint'):
        idx,t,r=frames[j.find('parent').get('link')]
        if j.get('name') in names:
            idx,t,r=names.index(j.get('name')),np.zeros(3),np.eye(3)
        elif j.find('origin') is not None:
            origin=j.find('origin')
            t=t+r@vector(origin,'xyz')
            r=r@Rotation.from_euler('xyz',vector(origin,'rpy')).as_matrix()
        frames[j.find('child').get('link')]=idx,t,r
    masses=np.zeros(24)
    moments=np.zeros((24,3))
    for link in robot.findall('link'):
        inertia=link.find('inertial')
        if inertia is None:continue
        idx,t,r=frames[link.get('name')]
        mass=float(inertia.find('mass').get('value'))
        origin=inertia.find('origin')
        masses[idx]+=mass
        moments[idx]+=mass*(t if origin is None else t+r@vector(origin,'xyz'))
    return torch.tensor(masses),torch.tensor(moments)
masses,moments=mass_offsets()
def solve(initial,rotation,constrained=False):
    q=torch.tensor(initial,requires_grad=True)
    shift_raw=(support[:,0]-support[:,1]).numpy()
    if stepping:
        from scipy.ndimage import maximum_filter1d
        lead=maximum_filter1d((shift_raw>0).astype(float),7)-maximum_filter1d((shift_raw<0).astype(float),7)
        lead[shift_raw!=0]=shift_raw[shift_raw!=0]
        lean=torch.tensor(gaussian_filter1d(lead,1.1))
    pitch=torch.zeros(n,requires_grad=constrained)
    optimizer=torch.optim.LBFGS([q,pitch],max_iter=115,line_search_fn='strong_wolfe')
    def closure():
        optimizer.zero_grad()
        skew=chain[0][2]
        angle=pitch[:,None,None]
        delta=torch.eye(3)+torch.sin(angle)*skew+(1-torch.cos(angle))*(skew@skew)
        p,r=forward(q,rotation@delta)
        loss=.003*q.square().sum()
        def match(a,b,w=1):
            return w*(unit(a)-unit(b)).square().sum()
        loss+=match(r[14][:,:,2],xyz[:,12]-xyz[:,0],3)
        loss+=match(r[14][:,:,1],xyz[:,16]-xyz[:,17])
        for side in range(2):
            leg,arm=6*side,15+4*side
            loss+=match(p[leg+3]-p[leg],xyz[:,4+side]-xyz[:,1+side],2)
            loss+=match(p[leg+4]-p[leg+3],xyz[:,7+side]-xyz[:,4+side],2)
            loss+=match(p[arm+3]-p[arm],xyz[:,18+side]-xyz[:,16+side])
            loss+=match(r[arm+3]@forearms[side],xyz[:,20+side]-xyz[:,18+side])
            normal_error=(r[leg+5][:,:,2]-torch.tensor([0.,0.,1.])).square().sum(1)
            weight=.25+support[:,side]*60 if constrained else 1
            loss+=(normal_error*weight).sum()
            toe=xyz[:,10+side]-xyz[:,7+side]
            loss+=match(r[leg+5][:,:,0],toe*torch.tensor([1.,1.,0.]),.3)
        loss+=((p[5]-p[11]-foot_goal)**2).sum()*((650 if stepping else 120) if constrained else 10)
        if constrained:
            first_moment=(rotation@delta)@moments[-1]
            for j in range(23):
                first_moment=first_moment+p[j]*masses[j]+r[j]@moments[j]
            com=first_moment/masses.sum()-(p[5]+p[11])/2
            if stepping:
                load=lean[:,None]*(p[5]-p[11])*.5
                error=com-load
                loss+=2400*error[:,0].square().sum()
                loss+=1200*(error[:,1]+.025).square().sum()
            if not stepping:loss+=120*(com[:,1].abs()-.022).relu().square().sum()
            loss+=.12*pitch.square().sum()+.8*pitch.diff().square().sum()
            loss+=100*((q-torch.tensor(high)).relu().square()+(torch.tensor(low)-q).relu().square()).sum()
            loss+=.25*q.diff(dim=0).square().sum()
        loss.backward()
        return loss
    optimizer.step(closure)
    if constrained:
        return q.detach().numpy(),pitch.detach().numpy()
    return q.detach().numpy()
initial=np.zeros((n,23))
for side in range(2):
    thigh=unit(xyz[:,4+side]-xyz[:,1+side])
    shin=unit(xyz[:,7+side]-xyz[:,4+side])
    knee=torch.acos((thigh*shin).sum(1).clamp(-1,1)).numpy()
    initial[:,side*6]=-knee*.65
    initial[:,side*6+3]=knee
    initial[:,side*6+4]=-knee*.35
    upper=xyz[:,18+side]-xyz[:,16+side]
    fore=xyz[:,20+side]-xyz[:,18+side]
    bend=torch.acos((unit(upper)*unit(fore)).sum(1).clamp(-1,1))
    initial[:,18+side*4]=np.pi/2-bend.numpy()
    local=np.einsum('nji,nj->ni',root,unit(upper).numpy())
    initial[:,15+side*4]=-np.arccos(np.clip(-local[:,2],-1,1))
    initial[:,16+side*4]=np.arcsin(np.clip(local[:,1],-.95,.95))
raw=solve(initial,torch.tensor(root))
smooth=gaussian_filter1d(root,1.5,axis=0)
u,_,v=np.linalg.svd(smooth)
root=u@v
rot=torch.tensor(root)
fit,pitch=solve(np.clip(raw,low,high),rot,True)
root=root@Rotation.from_euler('y',gaussian_filter1d(pitch,1.5)[:,None]).as_matrix()
rot=torch.tensor(root)
cap=np.minimum(speed,6.)
limited=np.clip(fit,low,high)
smoothed=gaussian_filter1d(limited,1.0 if stepping else 1.5,axis=0)
target=smoothed.copy()
for i in range(1,n):
    target[i]=target[i-1]+np.clip(target[i]-target[i-1],-cap/fps,cap/fps)
pos,ori=forward(torch.tensor(target),rot)
feet=torch.stack([pos[5],pos[11]],1).numpy()
desired=np.broadcast_to(stance,(n,3)).copy()
anchors=np.stack([desired/2,-desired/2],1)
anchors[:,:,2]-=anchors[:,:,2].min(1,keepdims=True)
anchors[:,:,2]+=.035
weights=gaussian_filter1d(support.numpy(),.8,axis=0)
weights[weights.sum(1)<.1]=1
translation=((anchors-feet)*weights[:,:,None]).sum(1)/weights.sum(1,keepdims=True)
translation[:,2]=.035-feet[:,:,2].min(1)
feet+=translation[:,None]
velocity=np.abs(np.diff(target,axis=0))*fps
assert np.isfinite(target).all() and (velocity<=cap+1e-8).all()
assert (target>=low-1e-8).all() and (target<=high+1e-8).all()
with h5py.File(base/'retarget_poses_g1.h5','w') as out:
    out.attrs['joint_names']=names
    out.attrs['fps']=fps
    out.attrs['source']=f'{seq} offline directional IK, approximate sole height, xyzw quaternion'
    out['joints']=target
    out['raw_joints']=raw
    out['limited_joints']=limited
    out['smoothed_joints']=smoothed
    out['root_pos']=translation
    out['root_quat']=Rotation.from_matrix(root).as_quat()
    for side,label in enumerate(['left','right']):out['contacts/'+label+'_foot']=contacts[:,side]
    out['limits']=limits
    out['speed_cap']=cap
time=np.arange(n)/fps
np.savetxt(base/'angles.csv',np.c_[time,raw,target],delimiter=',',comments='',header=','.join(['seconds']+[prefix+k for prefix in ['raw_','final_'] for k in names]))
fig,axes=plt.subplots(8,3,figsize=(15,18),sharex=True,layout='constrained')
for i,ax in enumerate(axes.flat):
    if i==23:
        ax.axis('off')
        continue
    ax.plot(time,np.rad2deg(raw[:,i]),color='#db7836',lw=1.3,label='Raw IK')
    ax.plot(time,np.rad2deg(target[:,i]),color='#12687c',lw=1.6,label='Constrained')
    ax.set_title(names[i][:-6].replace('_',' '),loc='left')
    ax.grid(alpha=.2)
axes[0,0].legend(fontsize=8)
fig.supxlabel('Time (s)')
fig.supylabel('Angle (degrees)')
fig.suptitle(f'{seq}     •     G1 joint references',fontsize=20)
fig.savefig(base/'curves.png',dpi=125)
peaks=find_peaks(target[:,[3,9]].mean(1),distance=45,height=1.3)[0] if action=='xiadun' else np.array([],dtype=int)
standing=(contacts[1:]&contacts[:-1])
motion=np.linalg.norm(np.diff(feet,axis=0),axis=2)[standing]
stats=dict(peaks=(peaks+1).tolist(),knees=np.rad2deg(target[peaks][:,[3,9]]).round(1).tolist(),raw_outside=int(((raw<low)|(raw>high)).sum()),raw_peak=float(abs(np.diff(raw,axis=0)).max()*fps),peak=float(velocity.max()),foot_step_mm=np.percentile(motion*1000,[50,95,100]).tolist(),foot_offset_mm=np.percentile(np.linalg.norm(feet-anchors,axis=2)[contacts]*1000,[50,95,100]).tolist())
for i in range(2):
    for label,a,b,vector in [('upper',16,18,pos[18+i*4]-pos[15+i*4]),('fore',18,20,ori[18+i*4]@forearms[i])]:
        err=torch.acos((unit(vector)*unit(xyz[:,b+i]-xyz[:,a+i])).sum(1).clamp(-1,1))
        stats[label+str(i)]=float(torch.rad2deg(err.mean()))
angle=torch.acos((ori[14][:,:,2]*unit(xyz[:,12]-xyz[:,0])).sum(1).clamp(-1,1))
stats['torso_deg']=float(torch.rad2deg(angle).mean())
stats['torso_p95']=float(torch.rad2deg(angle).quantile(.95))
stats['torso_bottom']=torch.rad2deg(angle)[peaks].tolist()
stats['lift']=np.ptp(feet[:,:,2],axis=0).tolist()
stats['clipped_speed']=int((np.abs(np.diff(smoothed,axis=0))*fps>cap).sum())
stats['limits_active']=int(((target<=low+1e-5)|(target>=high-1e-5)).sum())
print(stats)
(base/'stats.json').write_text(json.dumps(stats,indent=2))
