import math

from isaacsim import SimulationApp

# 04.6: "elbow"   |   04.7: "raise_hand"   |   05–06: "reach"
# 07: "vision"  桌面与 RGB-D 相机
DEMO = "vision"
TARGET_ID = "red"  # 仅用于 "reach"，也可以选 "blue"

config = {"headless": False}
if DEMO == "vision":
    config.update(width=960, height=540, limit_cpu_threads=4, multi_gpu=False, anti_aliasing=0)
simulation_app = SimulationApp(config)

import numpy as np
import isaacsim.core.experimental.utils.app as app_utils
from isaacsim.core.experimental.objects import DomeLight
from isaacsim.core.experimental.prims import RigidPrim
from isaacsim.core.rendering_manager import ViewportManager
from isaacsim.core.simulation_manager import SimulationManager

from simulation.environment import SimulationEnvironment
from simulation.robot import G1Robot
from simulation.reach import WRIST, show_targets, reach_target

# Absolute joint angles in degrees. The same key order is used for indices and angles.
RAISED_DEG = {
    "right_shoulder_pitch_joint": -85,
    "right_shoulder_roll_joint": -32,
    "right_shoulder_yaw_joint": -35,
    "right_elbow_joint": -22,
    "right_wrist_roll_joint": -20,
    "right_wrist_pitch_joint": 8,
    "right_wrist_yaw_joint": 0,
}


def smoothstep(alpha: float) -> float:
    """Map time progress in [0, 1] to motion progress with zero endpoint speeds."""
    return 3 * alpha**2 - 2 * alpha**3


def run_elbow_demo(robot):
    """04.6: move a single elbow joint to 30 degrees."""
    name = "right_elbow_joint"
    start_rad = robot.get_joint_pos(name)
    end_rad = math.radians(30)
    steps = round(2.0 / SimulationManager.get_physics_dt())
    start_time = SimulationManager.get_simulation_time()
    for step in range(1, steps + 1):
        progress = smoothstep(step / steps)
        target_rad = start_rad + (end_rad - start_rad) * progress
        robot.set_joint_target(name, target_rad)
        simulation_app.update()
        if step % 10 == 0 or step in (1, steps):
            elapsed = SimulationManager.get_simulation_time() - start_time
            actual_rad = robot.get_joint_pos(name)
            print(f"Step {step:3d}  t={elapsed:.3f}s  target={math.degrees(target_rad):.4f} deg  "
                  f"actual={math.degrees(actual_rad):.4f} deg")


def run_hand_raise(robot, wrist):
    """04.7: coordinate the seven right arm DOFs, hold, then return."""
    arm = robot.articulation
    indices = [robot.get_joint_index(name) for name in RAISED_DEG]
    start = arm.get_dof_positions(dof_indices=indices).numpy()[0].copy()
    raised = np.radians(list(RAISED_DEG.values()))
    lower, upper = arm.get_dof_limits(dof_indices=indices)
    if not np.all((lower.numpy()[0] <= raised) & (raised <= upper.numpy()[0])):
        raise ValueError("Raised pose exceeds the G1 joint limits")

    dt = SimulationManager.get_physics_dt()
    start_time = SimulationManager.get_simulation_time()

    def report(phase):
        xyz = wrist.get_world_poses()[0].numpy()[0]
        elapsed = SimulationManager.get_simulation_time() - start_time
        print(f"{phase:8s}  t={elapsed:.3f}s  right wrist xyz (m)={xyz.round(4)}")

    def move(q_from, q_to, seconds):
        steps = max(1, round(seconds / dt))
        for step in range(1, steps + 1):
            progress = smoothstep(step / steps)
            target = q_from + (q_to - q_from) * progress
            # One row per robot, one column per selected joint.
            arm.set_dof_position_targets(positions=target[None, :], dof_indices=indices)
            simulation_app.update()

    report("Start")
    move(start, raised, 2.0)
    report("Raised")
    # The drives keep their last targets while physics continues.
    for _ in range(round(1.0 / dt)):
        simulation_app.update()
    report("Held")
    move(raised, start, 2.0)
    report("Returned")


try:
    env = SimulationEnvironment()
    robot = G1Robot()
    if DEMO == "vision":
        from simulation.tabletop import build_tabletop, MAT_Z
        from simulation.vision import create_camera, capture_frame, save_frame

        objects = build_tabletop(env.stage)
        sensor = create_camera()
    elif DEMO == "elbow":
        pos, ori = robot.get_pose()
        print(pos)
        print(ori)
        robot.print_joint_info()
        print("Right elbow index:", robot.get_joint_index("right_elbow_joint"))
        print("Right shoulder indices:", robot.get_joint_index("right_shoulder", check_type="similar"))
    else:
        wrist = RigidPrim(f"{robot.prim_path}/{WRIST}")
        if DEMO == "reach":
            show_targets(env.stage)

    # Front-right view with fill light so the hand is visible against the torso.
    fill = DomeLight("/World/FillLight")
    fill.set_intensities(350)
    simulation_app.update()
    if DEMO == "vision":
        eye, look_at = [1.75, -2.42, 1.75], [0.31, 0.0, 0.69]
    elif DEMO == "reach":
        eye, look_at = [0.37, -1.42, 1.18], [0.14, -0.12, 1.01]
    else:
        eye, look_at = [2.3, -1.6, 1.3], [0.06, -0.04, 0.74]
    ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=eye, target=look_at)

    app_utils.play()
    try:
        for _ in range(10):
            simulation_app.update()
            if robot.articulation.is_physics_tensor_entity_valid():
                break
        else:
            raise RuntimeError("G1 physics did not initialize")

        if DEMO == "vision":
            # 先让物体落稳，再获取同一次更新的彩色图与深度图。
            for _ in range(round(0.75 / SimulationManager.get_physics_dt())):
                simulation_app.update()
            for name, body, half_height in objects:
                xyz = body.get_world_poses()[0].numpy()[0]
                print(f"{name} xyz (m)={xyz.round(4)}  gap={1000*(xyz[2]-half_height-MAT_Z):.2f} mm")
            rgb, depth = capture_frame(sensor, simulation_app)
            save_frame(rgb, depth)
        elif DEMO == "reach":
            reach_target(robot, wrist, TARGET_ID, simulation_app)
        elif DEMO == "raise_hand":
            run_hand_raise(robot, wrist)
        elif DEMO == "elbow":
            run_elbow_demo(robot)
        else:
            raise ValueError("Choose 'vision', 'reach', 'raise_hand' or 'elbow'")
    finally:
        app_utils.pause()

    while simulation_app.is_running():
        simulation_app.update()
finally:
    simulation_app.close()
