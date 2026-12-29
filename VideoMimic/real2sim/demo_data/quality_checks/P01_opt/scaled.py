from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
from stage2_optimization import megahunter_optimization as mh
from cg_costs import optimize_world_and_humans
mh.optimize_world_and_humans = optimize_world_and_humans
model='assets/body_models/smpl/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl'
def neutral(**kwargs):
    return mh.smplx.SMPL(model,gender='neutral',num_betas=10,batch_size=1)
mh.smplx.create=neutral
src='P01_xiadun/cam01'
mh.run_jax_alignment(world_env_path=sys.argv[1],bbox_dir=f'demo_data/input_masks/{src}/json_data',pose2d_dir=f'demo_data/input_2d_poses/{src}',smpl_dir='demo_data/quality_checks/P01_opt/height',out_dir=sys.argv[2],smpl_model_path=model,get_one_motion=False,gradient_thr=.15,post_temporal_smoothing=False,pose2d_alignment_weight=2500.0,smoothness_weight=8.0)
