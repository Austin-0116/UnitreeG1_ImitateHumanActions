import numpy as np,cv2,h5py,sys,json
from pathlib import Path
base=Path(__file__).parent
name=sys.argv[1]
seq='P01_'+name
folder=base/name
raw=folder/'raw'
src=Path('demo_data/input_images')/seq/'cam01'
n=len(list(src.glob('*.jpg')))
assert len(list(raw.glob('[0-9][0-9][0-9][0-9][0-9].npy')))==n
shape=folder/'shape'
shape.mkdir(exist_ok=True)
for f in (Path('demo_data/input_3d_meshes')/seq/'cam01').glob('*.pkl'):
    link=shape/f.name
    if not link.exists():link.symlink_to(f.resolve())
(shape/'known_betas.json').write_bytes((base.parent/'P01_opt/height/known_betas.json').read_bytes())
with h5py.File(next(base.glob('*'+seq+'*.h5'))) as f:
    g=f['monst3r_ga_output']
    K=g['00001/intrinsic'][()]
    A=g['00001/affine_matrix'][()]
    ratios=[]
    for key,v in g.items():
        z=np.load(raw/(key+'.npy'))
        bg=~v['dynamic_msk'][()].astype(bool)
        ratios.append(np.median(v['depths'][()][bg]/z[bg]))
    scale=float(np.median(ratios))
    print('relative scale',scale,np.percentile(ratios,[5,95]))
y,x=np.indices((512,288),dtype=np.float32)
rays=np.stack([(x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],np.ones_like(x)],-1)
out=Path('demo_data/input_megasam')/f'megasam_reconstruction_results_{seq}_cam01_frame_0_{n}_subsample_1.h5'
tmp=folder/'building.h5'
with h5py.File(tmp,'w') as f:
    g=f.create_group('monst3r_ga_output')
    for i in range(1,n+1):
        key=f'{i:05d}'
        z=np.load(raw/(key+'.npy'))*np.float32(scale)
        frame=g.create_group(key)
        frame['depths']=z
        frame['pts3d']=z[:,:,None]*rays
        frame['cam2world']=np.eye(4,dtype=np.float32)
        frame['intrinsic']=K
        frame['affine_matrix']=A
        frame['rgbimg']=cv2.resize(cv2.imread(str(src/(key+'.jpg'))),(288,512),interpolation=cv2.INTER_AREA)[:,:,::-1]
        mask=np.load(Path('demo_data/input_masks')/seq/'cam01/mask_data'/('mask_'+key+'.npz'))['mask']
        frame['dynamic_msk']=cv2.resize(mask,(288,512),interpolation=cv2.INTER_NEAREST)>0
        if i%200==0: print('built',i)
tmp.replace(out)
