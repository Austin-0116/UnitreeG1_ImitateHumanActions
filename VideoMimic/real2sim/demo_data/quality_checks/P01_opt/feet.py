from pathlib import Path
import numpy as np,h5py,json
q=Path(__file__).parent
a=np.load(q/'full/check.npz')
n=np.load(q/'normal.npy')
contacts=np.loadtxt(q.parent/'P01_bstro/xiadun.csv',delimiter=',',skiprows=1)[:,1:3].astype(bool)
for k in range(2):
    keep=contacts[1:,k]&contacts[:-1,k]
    foot=a['xyz'][:,10+k]
    plane=foot-(foot@n)[:,None]*n
    step=np.linalg.norm(np.diff(plane,axis=0),axis=1)
    print(k,keep.sum(),np.percentile(step[keep]*1000,[50,95,100]),np.percentile(np.linalg.norm(plane-np.median(plane,axis=0),axis=1)*1000,[50,95,100]))
with h5py.File(next((q/'full').glob('*.h5'))) as f:
    betas=f['our_pred_humans_smplx_params/1/betas'][()]
    print('shape',np.max(abs(betas-np.array(json.loads((q/'height/known_betas.json').read_text())['optimized_shape']))))
print('max mean',np.max(np.where(a['valid'],a['errors'],0).sum(1)/a['valid'].sum(1)))
