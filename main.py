import math
import os

from isaacsim import SimulationApp

# 04.6: "elbow"   |   04.7: "raise_hand"   |   05–06: "reach"
# 07–09: "vision"  G1 头部 RGB-D、OpenCV 识别与视觉定位
# 10: "visual_reach"  用头部视觉找到红方块，右手伸到方块前上方
# 11: "agent"  输入指令交给 VLM，或用数字单独测试技能
DEMO = "agent"
actions = None
if DEMO == "agent":
    from simulation.agent import read_task, run_task
    task, planner = read_task()
    from simulation.skill_api import parse_task, preflight

    if planner is None and (task.startswith(("{", "[")) or task in ("6", "6 chat", "7", "8", "8 chat")):
        scene, actions = parse_task(task)
        DEMO = {"desk": "agent", "arms": "unitree", "walk": "walk", "targets": "reach",
                "navigation": "navigation", "shelf": "pickup"}[scene]
    elif getattr(planner, "shelf", False):
        DEMO = "pickup"
    elif task == "4" and planner is None:
        DEMO = "unitree"
        actions = preflight("arms", [{"skill": "arm_demo"}])
    elif planner is None and task.split()[0] == "5":
        from simulation.walk_skills import walk_plan
        actions = preflight("walk", [{"skill": "stop_walking" if key == "stop" else key, "seconds": dt}
                                     for key, dt in walk_plan(task)])
        DEMO = "walk"
USE_CAMERA = DEMO in ("vision", "visual_reach", "agent")

TARGET_ID = "red"  # 仅用于 "reach"，也可以选 "blue"

config = {"headless": os.environ.get("G1_HEADLESS") == "1"}
if USE_CAMERA or DEMO in ("walk", "pickup", "navigation"):
    config.update(width=960, height=540, limit_cpu_threads=4, multi_gpu=False, anti_aliasing=0)
simulation_app = SimulationApp(config)

import numpy as np
import isaacsim.core.experimental.utils.app as app_utils
from isaacsim.core.experimental.objects import DomeLight
from isaacsim.core.experimental.prims import RigidPrim
from isaacsim.core.rendering_manager import ViewportManager
from isaacsim.core.simulation_manager import SimulationManager

from simulation.runtime import arms_api, desk_api, execute, navigation_api, save_run, walking_api, targets_api
from simulation.environment import SimulationEnvironment
from simulation.robot import G1Robot
from simulation.reach import WRIST, show_targets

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
    if DEMO in ("walk", "pickup", "navigation"):
        from isaacsim.sensors.experimental.physics import IMU, IMUSensor
        from simulation.locomotion import build_walk_grid, configure_feet
        # 单台 G1 的行走反馈和 ONNX 都在 CPU，任务 6 也用 CPU 跑物理。相机仍用 RTX。
        SimulationManager.setup_simulation(dt=0.005, device="cpu" if DEMO in ("pickup", "navigation") else None)
    robot = G1Robot()
    if DEMO in ("walk", "pickup", "navigation"):
        configure_feet(env.stage, robot)
        if DEMO == "pickup":
            from simulation.pick_scene import build_pick_scene
            from simulation.vision import create_camera
            from simulation.pickup import run_pick
            block = build_pick_scene(env.stage, .86, 1.145)
            sensor = create_camera(robot, env.stage)
        if DEMO == "navigation":
            from simulation.navigation import GOAL, build_course
            build_course(env.stage, actions[0].get("goal_m", GOAL))
        build_walk_grid(env.stage)
        imu = IMUSensor(IMU.create(f"{robot.prim_path}/pelvis/walk_imu"))
    elif USE_CAMERA:
        from simulation.tabletop import build_tabletop
        from simulation.vision import OUTPUT, create_camera
        from simulation.skills import DeskSkills

        build_tabletop(env.stage, skill_demo=(DEMO == "agent"))
        sensor = create_camera(robot, env.stage)
    elif DEMO == "unitree":
        wrist = RigidPrim(f"{robot.prim_path}/{WRIST}")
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

    # 视觉实验默认显示头部画面，切换到 Perspective 可从外部观察。
    fill = DomeLight("/World/FillLight")
    fill.set_intensities(500 if DEMO == "pickup" else 350)
    simulation_app.update()
    if DEMO == "pickup":
        eye, look_at = [3.2, -1.8, 1.44], [.52, .58, .7]
    elif DEMO == "navigation":
        eye, look_at = [1.25, -4.0, 4.2], [1.25, .18, .32]
    elif DEMO == "walk":
        eye, look_at = [2.85, -3.35, 1.72], [0.35, 0.0, 0.74]
    elif DEMO in ("visual_reach", "agent"):
        eye, look_at = [0.53, -1.22, 1.17], [0.3, -0.1, 0.96]
    elif DEMO == "unitree":
        eye, look_at = [1.12, -0.75, 1.31], [0.24, 0.0, 0.98]
    elif USE_CAMERA:
        eye, look_at = [1.75, -2.42, 1.75], [0.31, 0.0, 0.69]
    elif DEMO == "reach":
        eye, look_at = [0.37, -1.42, 1.18], [0.14, -0.12, 1.01]
    else:
        eye, look_at = [2.3, -1.6, 1.3], [0.06, -0.04, 0.74]
    ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=eye, target=look_at)

    if USE_CAMERA:
        from omni.kit.viewport.utility import get_active_viewport
        viewport = get_active_viewport()
        if viewport is not None:
            viewport.camera_path = sensor[0].authoring_object.paths[0]

    if DEMO in ("walk", "pickup", "navigation"):
        simulation_app.update()
    app_utils.play()
    try:
        for _ in range(10):
            simulation_app.update()
            if robot.articulation.is_physics_tensor_entity_valid():
                break
        else:
            raise RuntimeError("G1 physics did not initialize")

        if DEMO == "pickup":
            simulation_app.update()
            decide = None
            if planner:
                from simulation.skills import DeskSkills
                request = DeskSkills(robot, sensor, simulation_app).responsive(planner)

                def decide(rgb, feedback):
                    return request(task[6:].strip(), rgb, feedback)
            run_pick(robot, imu, sensor, block, simulation_app, chat=task in ("6 chat", "8 chat"),
                     actions=actions, planner=decide)
        elif DEMO in ("navigation", "walk"):
            simulation_app.update()
            bind = navigation_api if DEMO == "navigation" else walking_api
            execute(bind(robot, imu, simulation_app), actions)
        elif USE_CAMERA:
            # 先让物体落稳，再获取同一次更新的彩色图与深度图。
            for _ in range(round(0.75 / SimulationManager.get_physics_dt())):
                simulation_app.update()
            skills = DeskSkills(robot, sensor, simulation_app)
            if actions is not None:
                execute(desk_api(skills)[0], actions)
            elif DEMO == "agent":
                import json

                decide = skills.responsive(planner) if planner else None
                report = run_task(task, decide, skills)
                save_run(dict(report, scene="desk"))
                (OUTPUT / "agent.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            else:
                _, objects = skills.observe()
                if DEMO == "visual_reach":
                    skills.reach_object("red_cube", objects)
        elif DEMO == "reach":
            if actions is None:
                actions = [{"skill": "reach_target", "target": TARGET_ID}]
            execute(targets_api(robot, wrist, simulation_app), actions)
        elif DEMO == "unitree":
            api = arms_api(robot, simulation_app, SimulationManager.get_physics_dt(),
                           lambda: run_hand_raise(robot, wrist), lambda: run_elbow_demo(robot))
            execute(api, actions or [{"skill": "arm_demo"}])
        elif DEMO == "raise_hand":
            run_hand_raise(robot, wrist)
        elif DEMO == "elbow":
            run_elbow_demo(robot)
        else:
            raise ValueError("Choose 'agent', 'walk', 'unitree', 'visual_reach', 'vision', 'reach', 'raise_hand' or 'elbow'")
    finally:
        app_utils.pause()

    if os.environ.get("G1_EXIT_AFTER_TASK") != "1":
        while simulation_app.is_running():
            simulation_app.update()
finally:
    simulation_app.close()
