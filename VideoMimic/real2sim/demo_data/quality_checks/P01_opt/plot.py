from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
q=Path(__file__).parent
ref=np.load(q.parent/'P01_vimo/xiadun/projection.npz')
data=np.load(q/'full/check.npz')
x=data['frames']
assert len(x)==329 and np.array_equal(x,ref['frames'])
fig,axs=plt.subplots(2,1,figsize=(10,5.5),sharex=True,layout='constrained')
for a in axs:
    a.spines[['top','right']].set_visible(False)
    a.grid(axis='y',color='#e4e9ec')
    a.set_xlim(1,329)
    a.axvspan(197,204,color='#ebeef0')
for s,name,c in [(ref,'VIMO','#c55e2c'),(data,'MegaHunter','#036b78')]:
    e=np.where(ref['valid'],s['errors'],np.nan)
    axs[0].plot(x,np.nanmean(e,axis=1),color=c,label=f'{name}   {np.nanmean(e):.2f} px',lw=1.5)
axs[0].legend(frameon=False,ncol=2,loc='upper left')
axs[0].set_ylim(bottom=0,top=85)
axs[0].set_ylabel('Mean error (px)')
axs[0].set_title('P01   /   Squat     •     Reprojection on 12 body joints',loc='left',weight='bold')
axs[1].plot(x,ref['vitpose'][:,6:8,1].mean(1),label='ViTPose',color='#252949',lw=2)
axs[1].plot(x,data['uv'][:,6:8,1].mean(1),label='MegaHunter',color='#039387',lw=1.6,ls='--')
axs[1].invert_yaxis()
axs[1].set_ylabel('Hip midpoint y (px)')
axs[1].set_xlabel('Frame')
axs[1].legend(frameon=False,ncol=2,loc='lower right')
fig.savefig(q/'P01-squat-check.png',dpi=145)
