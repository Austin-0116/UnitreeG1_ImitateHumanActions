from pathlib import Path
import numpy as np,smplx,pickle,json
base=Path(__file__).parent
model=smplx.SMPL('assets/body_models/smpl/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl',gender='neutral')
y=model.v_template[:,1].numpy()
basis=model.shapedirs[:,1,:10].numpy()
for person,target in [('P02',1.73),('P03',1.68),('P04',1.78)]:
    sequences={}
    for src in sorted(Path('demo_data/input_3d_meshes').glob(person+'_*/cam01')):
        betas=[]
        for file in sorted(src.glob('smpl_params_*.pkl')):
            with file.open('rb') as f:
                betas.append(pickle.load(f)[1]['smpl_params']['betas'])
        sequences[src.parent.name]=np.mean(betas,axis=0).reshape(10)
    assert len(sequences)==6
    mean=np.mean(list(sequences.values()),axis=0).astype(float)
    shape=mean.copy()
    for _ in range(8):
        surface=y+basis@shape
        direction=basis[surface.argmax()]-basis[surface.argmin()]
        initial=y+basis@mean
        error=target-(initial[surface.argmax()]-initial[surface.argmin()])
        shape=mean+direction*(error/(direction@direction))
    actual=np.ptp(y+basis@shape)
    assert abs(actual-target)<1e-5
    record=dict(target_height=target,template_height=float(actual),original_height=float(np.ptp(y+basis@mean)),optimized_shape=[shape.tolist()])
    print(person,record)
    (base/(person+'.json')).write_text(json.dumps(record,indent=2))
