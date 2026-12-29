"""Run with Isaac Lab -p single_axis.py --headless, or Python single_axis.py --offline."""
import argparse, csv, json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HZ = 120
TESTS = [(side + "_" + joint + "_joint", amp)
         for joint, amp in [("elbow_roll", 15), ("shoulder_pitch", 8),
                            ("shoulder_roll", 5), ("shoulder_yaw", 8), ("elbow_pitch", 10)]
         for side in ("right", "left")] + [("torso_joint", 8)]

def samples(amp):
    for sign in (1, -1):
        for step in range(1, 361):
            u = min(step, 360-step, 120)/120
            yield sign*amp*(1-math.cos(math.pi*u))/2

def offline():
    import numpy as np
    from scipy.spatial.transform import Rotation
    raw = json.loads((ROOT/"lab37.json").read_text())
    joints = {j["name"]:j for j in raw["joints"]}
    assert raw["fixed_base"] and len(joints)==37
    with (ROOT/"offline_axis.csv").open("w",newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["joint","id","min_target_deg","max_target_deg","peak_deg_s",
                         "marker","positive_dx_mm","positive_dy_mm","positive_dz_mm"])
        for name,amp in TESTS:
            j=joints[name]
            offset=np.array(list(samples(amp)))
            angles=j["default_joint_pos"]+np.deg2rad(offset)
            speed=np.max(np.abs(np.diff(angles)))*HZ
            lo,hi=j["soft_joint_pos_limits"]
            assert lo<=angles.min() and angles.max()<=hi and speed<=j["actuator"][2]
            assert offset[-1]==0 and min(offset)==-amp and max(offset)==amp
            marker=("left" if name.startswith("left") else "right")+"_three_joint"
            v=np.array(joints[marker]["xyz"])-j["xyz"]
            axis=np.array(j["world_axis"])
            # Rigid downstream chain at the sampled pose. No physics or controller.
            delta=(Rotation.from_rotvec(axis*np.deg2rad(amp)).apply(v)-v)*1000
            writer.writerow([name,j["id"],*np.round(np.rad2deg([min(angles),max(angles)]),3),
                             round(math.degrees(speed),3),marker,*delta.round(3)])

def run(app,args):
    import torch
    import isaaclab.sim as sim
    from isaaclab.assets import Articulation
    from isaaclab_assets.robots.unitree import G1_CFG
    world=sim.SimulationContext(sim.SimulationCfg(dt=1/HZ,device=args.device))
    world.set_camera_view([2.4,-1.6,1.4],[0,0,0.85])
    light=sim.DomeLightCfg(intensity=2000.)
    light.func("/World/Light",light)
    cfg=G1_CFG.copy()
    cfg.prim_path="/World/G1"
    cfg.spawn.usd_path=str(ROOT.parent/"isaaclab_smoke_test/assets/g1.usd")
    cfg.spawn.articulation_props.fix_root_link=True
    r=Articulation(cfg)
    world.reset()
    assert r.is_fixed_base
    d=r.data
    default=d.default_joint_pos.clone()
    target=default.clone()
    r.write_joint_state_to_sim(default,d.default_joint_vel.clone())
    r.reset()
    def step():
        if not app.is_running():
            raise RuntimeError("Simulation interrupted")
        r.set_joint_position_target(target)
        r.write_data_to_sim()
        world.step(render=args.render_test)
        r.update(world.get_physics_dt())
        if not torch.isfinite(d.joint_pos).all():
            raise RuntimeError("Invalid joint state")
    for _ in range(HZ*2):
        step()
    with (ROOT/"sim_trace.csv").open("w",newline="") as file:
        writer=csv.writer(file)
        writer.writerow(["joint","id","time_s","target_deg","actual_deg","error_deg","velocity_deg_s"])
        for name,amp in TESTS:
            i=r.joint_names.index(name)
            lo,hi=d.soft_joint_pos_limits[0,i].tolist()
            center=float(default[0,i])
            assert lo<=center-math.radians(amp) and center+math.radians(amp)<=hi
            values=[]
            for k,offset in enumerate([*samples(amp),*([0]*HZ)],1):
                target[0,i]=center+math.radians(offset)
                step()
                goal=math.degrees(center)+offset
                actual=math.degrees(float(d.joint_pos[0,i]))
                values.append(actual)
                writer.writerow([name,i,k/HZ,goal,actual,actual-goal,math.degrees(float(d.joint_vel[0,i]))])
            file.flush()
            print(name,"positive, negative, returned (deg)",values[239],values[599],values[-1],flush=True)
    print("FINISHED",len(TESTS),flush=True)

if __name__=="__main__":
    if sys.argv[1:]==["--offline"]:
        offline()
    else:
        from isaaclab.app import AppLauncher
        parser=argparse.ArgumentParser()
        AppLauncher.add_app_launcher_args(parser)
        args=parser.parse_args()
        args.render_test=bool(args.livestream > 0 or not args.headless)
        app=AppLauncher(args).app
        try:
            run(app,args)
        finally:
            app.close(wait_for_replicator=False,skip_cleanup=True)

