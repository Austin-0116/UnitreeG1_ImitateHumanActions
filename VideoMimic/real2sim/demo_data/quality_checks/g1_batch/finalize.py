from pathlib import Path
import h5py,numpy as np,sys,json
from scipy.spatial.transform import Rotation
base=Path(__file__).parent
for seq in (base/'list').read_text().split():
    folder=base/seq
    with h5py.File(folder/'retarget_poses_g1.h5','r+') as f:
        f.attrs['contact_source']='Human BSTRO with geometric review; robot support assumption in support/'
        f.attrs['source']=seq+' offline directional IK, approximate sole geometry, root quaternion xyzw'
        contact=np.stack([f['contacts/'+s+'_foot'][:] for s in ['left','right']],1)
        support=contact if seq.endswith('tabu') else np.ones_like(contact)
        for i,s in enumerate(['left','right']):
            f.require_dataset('support/'+s+'_foot',shape=(len(contact),),dtype=bool)[:]=support[:,i]
        quat=f['root_quat'][:]
        sign=np.where(np.sum(quat[:-1]*quat[1:],axis=1)<0,-1,1)
        quat[1:]*=np.cumprod(sign)[:,None]
        f['root_quat'][:]=quat
        if 'pre_ground_root' not in f:f['pre_ground_root']=f['root_pos'][:]
        pos=f['pre_ground_root'][:]
        balance=np.loadtxt(folder/'balance.csv',delimiter=',')
        if 'corner_min' not in f:f['corner_min']=balance[:,4]
        pos[:,2]-=f['corner_min'][:]
        f['root_pos'][:]=pos
