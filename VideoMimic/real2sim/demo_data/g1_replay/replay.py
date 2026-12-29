"""Isaac Lab 2.3.2 fixed-base reference player. No hardware interfaces."""
import argparse
import json
import subprocess
import time
from pathlib import Path
from isaaclab.app import AppLauncher

here = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument('--motion',type=Path,default=here/'wave.h5')
p.add_argument('--out',type=Path,default=here/'wave_run')
p.add_argument('--profile',choices=['edu','source'],default='edu')
p.add_argument('--mode',choices=['kinematic','pd'],default='pd')
p.add_argument('--speed',type=float,default=2.)
p.add_argument('--movie',action='store_true')
p.add_argument('--repeat',type=int,default=1)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
if args.movie:
    args.enable_cameras=True
if args.repeat<1:
    p.error('repeat must be positive')
visible = args.livestream>0 or not args.headless
launcher = AppLauncher(args)
app = launcher.app
import numpy as np
import torch
import isaaclab.sim as sim
from isaaclab.assets import Articulation
from isaaclab_assets.robots.unitree import G1_29DOF_CFG
from motion import plan,HZ

def play():
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    scene=sim.SimulationContext(sim.SimulationCfg(dt=1/HZ,device=args.device,render_interval=4))
    sky=sim.DomeLightCfg(intensity=1800.)
    sky.func('/World/Sky',sky)
    light=sim.DistantLightCfg(intensity=2200.)
    light.func('/World/Sun',light,orientation=(.866,.5,0.,0.))
    floor=sim.CuboidCfg(size=(30.,30.,.1),visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.15,.22,.31)))
    floor.func('/World/Floor',floor,translation=(0.,0.,-.08))
    cfg=G1_29DOF_CFG.copy()
    cfg.prim_path='/World/G1'
    cfg.spawn.articulation_props.fix_root_link=True
    r=Articulation(cfg)
    scene.reset()
    assert r.is_fixed_base
    d=r.data
    names=list(r.joint_names)
    zero=d.default_joint_pos.clone()
    vel=torch.zeros_like(zero)
    full,raw,meta=plan(args.motion,names,zero[0].cpu().numpy(),d.soft_joint_pos_limits[0].cpu().numpy(),
                       args.profile,args.speed)
    meta.update(mode=args.mode,motion=args.motion.name,model='G1_29DOF_CFG',fixed_base=True)
    print('PLAN',meta,flush=True)
    ids=[names.index(n) for n in meta['names']]
    wrist=r.body_names.index('right_wrist_roll_link')
    shoulder=r.body_names.index('right_shoulder_pitch_link')
    track=torch.as_tensor(full,device=r.device,dtype=zero.dtype)
    r.write_joint_state_to_sim(zero,vel)
    r.reset()
    scene.set_camera_view(eye=(.48,2.30,1.23),target=(.07,0.,.87))
    encoder=None
    if args.movie:
        import omni.replicator.core as rep
        product=rep.create.render_product('/OmniverseKit_Persp',(800,720))
        rgb=rep.AnnotatorRegistry.get_annotator('rgb',device='cpu')
        rgb.attach([product])
        encoder=subprocess.Popen(['ffmpeg','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
            '-s','800x720','-r','30','-i','-','-c:v','libx264','-threads','2','-crf','18',
            '-pix_fmt','yuv420p','-movflags','+faststart',str(out/'wave.mp4')],stdin=subprocess.PIPE)
    try:
        for i in range(HZ):
            r.set_joint_position_target(zero)
            r.write_data_to_sim()
            scene.step(render=args.movie and i%4==0)
            r.update(1/HZ)
        for cycle in range(args.repeat):
            rows=[]
            start=time.monotonic()
            for i,q in enumerate(track):
                if not app.is_running():
                    raise RuntimeError('Stopped during playback')
                goal=q[None,:]
                if args.mode=='kinematic':
                    r.write_joint_state_to_sim(goal,vel)
                    scene.forward()
                else:
                    r.set_joint_position_target(goal)
                    r.write_data_to_sim()
                    scene.step(render=False)
                r.update(1/HZ)
                rows.append(torch.cat((d.joint_pos[0,ids],d.body_link_pos_w[0,wrist],
                                       d.body_link_pos_w[0,shoulder])).clone())
                if (visible or args.movie) and i%4==0:
                    scene.render()
                    if args.movie and not cycle:
                        pixels=np.asarray(rgb.get_data())
                        if pixels.shape[:2]!=(720,800):
                            raise RuntimeError('Empty frame '+str(pixels.shape))
                        encoder.stdin.write(pixels[:,:,:3].tobytes())
                    if visible:
                        time.sleep(max(0.,start+i/HZ-time.monotonic()))
            a=torch.stack(rows).cpu().numpy()
            if not np.isfinite(a).all():
                raise RuntimeError('Invalid state')
            if not cycle:
                np.savez_compressed(out/'trace.npz',target=full[:,ids],actual=a[:,:len(ids)],
                                    wrist=a[:,-6:-3],shoulder=a[:,-3:],raw=raw)
                (out/'meta.json').write_text(json.dumps(meta,indent=2))
                print('WRIST Z',a[:,-4].min(),a[:,-4].max(),flush=True)
    finally:
        if encoder:
            encoder.stdin.close()
            if encoder.wait()!=0:
                raise RuntimeError('Video encoding failed')
    print('REPLAY_DONE',out,flush=True)

try:
    play()
finally:
    app.close(wait_for_replicator=False,skip_cleanup=True)

