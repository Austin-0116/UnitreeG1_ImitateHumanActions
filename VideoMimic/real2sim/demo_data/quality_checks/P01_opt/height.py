from pathlib import Path
import torch,smplx,numpy as np,json,pickle
src=Path('demo_data/input_3d_meshes/P01_xiadun/cam01')
dest=Path(__file__).parent/'height'
dest.mkdir(exist_ok=True)
betas=[]
for file in sorted(src.glob('smpl_params_*.pkl')):
    with file.open('rb') as f:
        betas.append(pickle.load(f)[1]['smpl_params']['betas'])
    link=dest/file.name
    if not link.exists():
        link.symlink_to(file.resolve())
assert len(betas)==329
body=smplx.SMPL('assets/body_models/smpl/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl',gender='neutral',num_betas=10)
mean=np.mean(betas,axis=0).astype(float)
y=body.v_template[:,1].numpy()
basis=body.shapedirs[:,1,:10].numpy()
shape=mean.copy()
target=1.80
for _ in range(8):
    surface=y+basis@shape
    direction=basis[surface.argmax()]-basis[surface.argmin()]
    initial=y+basis@mean
    error=target-(initial[surface.argmax()]-initial[surface.argmin()])
    shape=mean+direction*(error/(direction@direction))
actual=np.ptp(y+basis@shape)
assert abs(actual-target)<1e-5
record=dict(target_height=target,template_height=float(actual),original_height=float(np.ptp(y+basis@mean)),optimized_shape=[shape.tolist()])
print(record)
(dest/'known_betas.json').write_text(json.dumps(record,indent=2))
