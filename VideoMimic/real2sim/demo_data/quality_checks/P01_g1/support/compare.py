from balance import transforms,base,h5py,np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation
with h5py.File(base.parent.parent/'P01_opt/ground/gravity_calibrated_keypoints.h5') as f:
    human=f['joints/1'][:]
with h5py.File(base/'P01-xiadun-G1.h5') as f:
    angles=f['joints'][:]
robot=np.stack([transforms[k if k=='pelvis' else k+'_link'][0] for k in ['pelvis','left_hip_pitch','right_hip_pitch','torso','left_knee','right_knee','left_ankle_roll','right_ankle_roll','left_shoulder_pitch','right_shoulder_pitch','left_elbow','right_elbow','left_wrist_yaw','right_wrist_yaw']],axis=1)
robot[:,3]=robot[:,8:10].mean(1)
person=human[:,[0,1,2,12,4,5,7,8,16,17,18,19,20,21]].copy()
person[:,3]=person[:,8:10].mean(1)
fig,axes=plt.subplots(2,5,figsize=(13,7),layout='constrained')
for row,(points,label) in enumerate([(person,'Human'),(robot,'G1')]):
    points-=np.median(points[:,6:8].mean(1),axis=0)
    points/=np.percentile(points[:,3,2],95)
    for ax,i in zip(axes[row],[43,60,76,92,110]):
        for path,color in [([0,3],'#333b46'),([6,4,1,0],'#067b86'),([7,5,2,0],'#ca642c'),([3,8,10,12],'#067b86'),([3,9,11,13],'#ca642c')]:
            x,y,z=points[i,path].T
            ax.plot(-.94*y+.34*x,z,'o-',color=color,lw=3,ms=5)
        ax.axhline(0,color='#cad0d2')
        ax.set(xlim=(-.59,.59),ylim=(-.13,1.13),aspect='equal')
        ax.axis('off')
        ax.set_title(f'{label}   /   {i+1}',fontsize=11,loc='left')
fig.suptitle('P01   /   Squat     •     ankle-centred side view     •     teal left, orange right',fontsize=15)
fig.savefig(base/'P01-G1-poses.png',dpi=110)
