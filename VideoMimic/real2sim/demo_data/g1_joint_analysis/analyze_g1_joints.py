"""Run with Isaac Lab 2.3.2, e.g. ./isaaclab.sh -p /path/analyze_g1_joints.py --headless."""
import argparse, json, hashlib, math
from pathlib import Path
from datetime import datetime, timezone
from isaaclab.app import AppLauncher

root = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument('--variant29', action='store_true')
p.add_argument('--usd', type=str)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app
import isaaclab.sim as sim
from isaaclab.assets import Articulation
from isaaclab_assets.robots.unitree import G1_CFG, G1_29DOF_CFG
from pxr import UsdPhysics, UsdGeom, Gf
import omni.usd
import torch

def run():
    world = sim.SimulationContext(sim.SimulationCfg(dt=1/120, device=args.device))
    floor = sim.CuboidCfg(size=(12.,12.,0.1), collision_props=sim.CollisionPropertiesCfg())
    floor.func('/World/Floor', floor, translation=(0.,0.,-0.05))
    cfg = (G1_29DOF_CFG if args.variant29 else G1_CFG).copy()
    cfg.prim_path = '/World/G1'
    if args.usd or not args.variant29:
        cfg.spawn.usd_path = str(Path(args.usd).resolve() if args.usd else root.parent/'isaaclab_smoke_test/assets/g1.usd')
    cfg.spawn.articulation_props.fix_root_link = True
    r = Articulation(cfg)
    world.reset()
    d = r.data
    q = d.default_joint_pos.clone()
    r.write_joint_state_to_sim(q,d.default_joint_vel.clone())
    r.reset()
    for _ in range(120):
        r.set_joint_position_target(q)
        r.write_data_to_sim()
        world.step(render=False)
        r.update(world.get_physics_dt())
    stage = omni.usd.get_context().get_stage()
    rev = {x.GetName(): UsdPhysics.RevoluteJoint(x) for x in stage.Traverse()
           if str(x.GetPath()).startswith('/World/G1/') and x.IsA(UsdPhysics.RevoluteJoint)}
    bodies = {n:k for k,n in enumerate(r.body_names)}
    motor = {}
    for label,drive in r.actuators.items():
        for idx,name in enumerate(drive.joint_names):
            motor[name]=(label,float(drive.effort_limit[0,idx]),float(drive.velocity_limit[0,idx]))
    rows = []
    for i,n in enumerate(r.joint_names):
        j = rev[n]
        parent, child = [str(rel.GetTargets()[0]).split('/')[-1] for rel in (j.GetBody0Rel(),j.GetBody1Rel())]
        axis = str(j.GetAxisAttr().Get())
        v = j.GetLocalRot0Attr().Get().Transform(Gf.Vec3f.Axis('XYZ'.index(axis)))
        k = bodies[parent]
        rot = d.body_link_quat_w[0,k].tolist()
        orientation = Gf.Quatd(rot[0],Gf.Vec3d(*rot[1:]))
        pos = Gf.Vec3d(*d.body_link_pos_w[0,k].tolist()) + orientation.Transform(Gf.Vec3d(j.GetLocalPos0Attr().Get()))
        row = dict(actuator=motor[n],id=i,name=n,parent=parent,child=child,axis=axis,
                   parent_axis=list(v), world_axis=list(orientation.Transform(Gf.Vec3d(v))), xyz=list(pos))
        for field in ['default_joint_pos','joint_pos','joint_vel','joint_pos_limits','soft_joint_pos_limits',
                      'joint_vel_limits','joint_effort_limits','soft_joint_vel_limits']:
            row[field] = getattr(d,field)[0,i].tolist()
        rows.append(row)
    assert len(set(r.joint_names))==len(rows) and torch.isfinite(d.joint_pos).all() and torch.isfinite(d.joint_vel).all()
    out = root/('lab29.json' if args.variant29 else 'lab37.json')
    src = cfg.spawn.usd_path
    result = dict(mass_kg=float(d.default_mass.sum()),utc=datetime.now(timezone.utc).isoformat(),usd=src,device=str(world.device),steps=120,
                  fixed_base=bool(r.is_fixed_base), dt_s=world.get_physics_dt(),joints=rows,
                  sha256=hashlib.sha256(Path(src).read_bytes()).hexdigest() if Path(src).is_file() else None)
    out.write_text(json.dumps(result,indent=2,allow_nan=False))
    print("EXTRACTED",len(rows),out,flush=True)

try:
    run()
finally:
    app.close(wait_for_replicator=False,skip_cleanup=True)
