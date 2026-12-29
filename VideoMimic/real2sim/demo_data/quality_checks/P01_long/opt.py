from pathlib import Path
import sys,os,h5py,numpy as np
base=Path(__file__).parent
sys.path[:0]=[str(Path.cwd()),str(base.parent/'P01_opt')]
from stage2_optimization import megahunter_optimization as mh
from cg_costs import optimize_world_and_humans
mh.optimize_world_and_humans=optimize_world_and_humans
model='assets/body_models/smpl/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl'
def neutral(**kwargs):
    return mh.smplx.SMPL(model,gender='neutral',num_betas=10,batch_size=1)
mh.smplx.create=neutral
name=sys.argv[1]
seq='P01_'+name
folder=base/name
src=next(Path('demo_data/input_megasam').glob('*'+seq+'*.h5'))
start,end=map(int,sys.argv[2:4])
def load(f):
    group=f['monst3r_ga_output']
    return {'monst3r_ga_output':{key:{k:v[()] for k,v in group[key].items()} for key in sorted(group)[start:end]}}
mh.load_dict_from_hdf5=load
def masks(path,frames):
    # The repository tests ~mask at 288 x 512 coordinates. Exclude the background.
    with h5py.File(src) as f:
        return {i:~f[f'monst3r_ga_output/{i:05d}/dynamic_msk'][()] for i in frames}
mh.get_mask_init_data=masks
def save(f,output):
    group=output['our_pred_humans_smplx_params'][1]
    keys=np.asarray(output['person_frame_info_list'][1]).astype(int).ravel()
    assert np.array_equal(keys,np.arange(start+1,end+1)),keys
    g=output['our_pred_world_cameras_and_structure']
    sample=g[f'{start+1:05d}']
    with h5py.File(src) as orig:
        raw=orig[f'monst3r_ga_output/{start+1:05d}/pts3d'][()]
    scale=np.median(sample['pts3d'][:,:,2]/raw[:,:,2])
    assert np.isfinite(scale) and scale>0
    path=folder/f'part_{start}.npz'
    tmp=folder/f'part_{start}.tmp.npz'
    np.savez(tmp,frames=keys,scale=scale,**group)
    tmp.replace(path)
mh.save_dict_to_hdf5=save
mh.run_jax_alignment(world_env_path=str(src),bbox_dir=f'demo_data/input_masks/{seq}/cam01/json_data',pose2d_dir=f'demo_data/input_2d_poses/{seq}/cam01',smpl_dir=str(folder/'shape'),out_dir=str(folder/'scratch'),smpl_model_path=model,get_one_motion=False,gradient_thr=.15,post_temporal_smoothing=False,pose2d_alignment_weight=2500.,smoothness_weight=8.)
