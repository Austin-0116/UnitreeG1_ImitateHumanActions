"""Single-person VideoMimic Stage 4, fixed-base joint reference. All angles in radians."""
from pathlib import Path
import json
import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'g1_joint_analysis'
NAMES = json.loads((DATA/'vm_order.json').read_text())
HZ = 120
SKIP = {'waist_roll_joint', 'waist_pitch_joint'}


def synthetic(path):
    defaults = {j['name']: j['default_joint_pos'] for j in
                json.loads((DATA/'lab29.json').read_text())['joints']}
    t = np.arange(181)/30
    q = np.tile([defaults[n] for n in NAMES], (len(t),1))
    raised = .5-.5*np.cos(np.pi*np.clip(np.minimum(t,6-t)/1.5,0,1))
    swing = np.sin(2*np.pi*(t-1.5))*np.sin(np.pi*np.clip((t-1.5)/3,0,1))**2
    for n, v in {'shoulder_pitch':-1.21*raised, 'shoulder_roll':-.42*raised,
                 'shoulder_yaw':-.12*raised+.48*swing, 'elbow':-.43*raised}.items():
        q[:,NAMES.index('right_'+n+'_joint')] = v
    with h5py.File(path,'w') as f:
        f.attrs['fps'] = 30.
        f.attrs['joint_names'] = NAMES
        f.attrs['source'] = 'synthetic right arm; no human data'
        f['joints'] = q
        f['root_pos'] = np.tile([0.,0.,.75],(len(t),1))
        f['root_quat'] = np.tile([0.,0.,0.,1.],(len(t),1))
        for side in ['left','right']:
            f['contacts/'+side+'_foot'] = np.ones(len(t))


def read(path):
    with h5py.File(path,'r') as f:
        def get(key):
            return f.attrs[key] if key in f.attrs else f[key][()]
        names = [n.decode() if isinstance(n,bytes) else str(n) for n in get('joint_names')]
        if len(names)!=len(NAMES) or set(names)!=set(NAMES):
            raise ValueError(f'Expected 23 unique Stage 4 names. Difference: {set(names)^set(NAMES)}')
        fps = float(np.asarray(get('fps')).item())
        q = np.asarray(get('joints'),dtype=float)
        if not np.isfinite(fps) or not 0 < fps <= HZ or q.ndim!=2 or q.shape[1]!=23 or len(q)<2:
            raise ValueError('Expected Nx23 and 0 < fps <= 120, at least two frames')
        if not np.isfinite(q).all() or np.max(np.abs(q))>2*np.pi:
            raise ValueError('Invalid angles. Expected finite radians')
        for key,width in [('root_pos',3),('root_quat',4),('contacts/left_foot',1),('contacts/right_foot',1)]:
            if key not in f:
                continue
            a = f[key][()]
            if a.shape not in ([(len(q),),(len(q),1)] if width==1 else [(len(q),width)]) or not np.isfinite(a).all():
                raise ValueError('Invalid '+key)
            if key=='root_quat' and np.max(np.abs(np.linalg.norm(a,axis=1)-1))>.01:
                raise ValueError('Invalid xyzw quaternion')
        return fps,q[:,[names.index(n) for n in NAMES]]


def plan(path,names,zero,limits,profile='edu',speed=2.0):
    fps,q = read(path)
    if profile not in ('edu','source') or not 0<speed<=3:
        raise ValueError('Unsupported profile or target speed')
    active = [n for n in NAMES if profile=='source' or n not in SKIP]
    ids = [names.index(n) for n in active]
    src = q[:,[NAMES.index(n) for n in active]]
    t = np.arange(len(q))/fps
    grid = np.linspace(0,t[-1],round(t[-1]*HZ)+1)
    raw = np.stack([np.interp(grid,t,col) for col in src.T],axis=1)
    lo,hi = limits[ids].T
    home = zero[ids]
    if np.any(home<lo) or np.any(home>hi):
        raise ValueError('Home outside limits')
    clipped = raw.clip(lo,hi)
    padded = np.pad(clipped,((4,4),(0,0)),mode='edge')
    smooth = sum(w*padded[i:i+len(raw)] for i,w in enumerate([1,2,3,4,5,4,3,2,1]))/25
    def blend(a,b):
        count=max(HZ,int(np.ceil(np.max(abs(b-a))*np.pi*HZ/(2*speed))))
        return a+(.5-.5*np.cos(np.pi*np.arange(count)[:,None]/count))*(b-a)
    pre,post = blend(home,smooth[0]),blend(smooth[-1],home)
    desired = np.vstack([pre,smooth,post,np.tile(home,(HZ,1))])
    target = desired.copy()
    for i in range(1,len(target)):
        target[i] = target[i-1]+(desired[i]-target[i-1]).clip(-speed/HZ,speed/HZ)
    if not np.allclose(target[-1],home,atol=1e-6):
        raise ValueError('Cannot return to home at this speed')
    full = np.tile(zero.astype(float),(len(target),1))
    full[:,ids] = target
    meta = dict(profile=profile,fps=fps,input_frames=len(q),hz=HZ,steps=len(target),
                start=len(pre),frames=len(raw),names=active,ignored=sorted(set(NAMES)-set(active)),
                clipped_values=int(np.count_nonzero(raw!=clipped)),
                speed_limited_values=int(np.count_nonzero(abs(target-desired)>1e-7)),
                peak_target_speed=float(abs(np.diff(target,axis=0)).max()*HZ))
    return full,raw,meta


if __name__=='__main__':
    synthetic(HERE/'wave.h5')

