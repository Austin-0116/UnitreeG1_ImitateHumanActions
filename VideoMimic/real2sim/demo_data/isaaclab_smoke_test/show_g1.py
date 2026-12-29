"""Show a fixed-base G1 in Isaac Lab. Use --livestream 2 for LAN WebRTC."""
from pathlib import Path
import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch
import isaaclab.sim as sim
from isaaclab.assets import Articulation
from isaaclab_assets.robots.unitree import G1_CFG

def main():
    world = sim.SimulationContext(sim.SimulationCfg(dt=1/120, device=args.device, render_interval=2))
    floor = sim.CuboidCfg(size=(12.,12.,0.1), collision_props=sim.CollisionPropertiesCfg(),
        visual_material=sim.PreviewSurfaceCfg(diffuse_color=(0.24,0.31,0.39)))
    floor.func("/World/Floor", floor, translation=(0.,0.,-0.05))
    light = sim.DomeLightCfg(intensity=1800.)
    light.func("/World/Sky", light)
    sun = sim.DistantLightCfg(intensity=2400.)
    sun.func("/World/Sun", sun, orientation=(0.866,0.,0.5,0.))
    cfg = G1_CFG.copy()
    cfg.prim_path = "/World/G1"
    cfg.spawn.usd_path = str(Path(__file__).resolve().parent/"assets"/"g1.usd")
    cfg.spawn.articulation_props.fix_root_link = True
    robot = Articulation(cfg)
    world.reset()
    world.set_camera_view(eye=[2.6,1.35,1.15], target=[0.,0.,0.69])
    target = robot.data.default_joint_pos.clone()
    robot.write_joint_state_to_sim(target, robot.data.default_joint_vel.clone())
    robot.reset()
    print("G1 joints:", robot.num_joints, robot.joint_names, flush=True)
    i = 0
    while app.is_running() and (not args.steps or i < args.steps):
        robot.set_joint_position_target(target)
        robot.write_data_to_sim()
        world.step(render=(i % 2 == 0))
        robot.update(world.get_physics_dt())
        i += 1
        if i == 120:
            assert torch.isfinite(robot.data.joint_pos).all()
            assert torch.isfinite(robot.data.joint_vel).all()
            print("G1 ready: 120 steps, finite joint states, fixed base", flush=True)

try:
    main()
finally:
    app.close()
