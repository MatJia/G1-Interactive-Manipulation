"""10. 静止桌面上的视觉伸手实验。只接收当前检测结果、关节读数和驱动接口。"""
import numpy as np

from .arm_kinematics import CHAIN, forward, inverse

# 骨盆系中，+X 向前，+Y 向左，+Z 向上。相对可见表面点留出指节长度和高度。
HOVER_OFFSET = np.array([-0.045, 0., 0.065])
MAX_SPEED = 1.2  # 关节目标速度上限，rad/s


def object_id(obj):
    return f'{obj["color"]}_{obj["shape"]}'


def select_goal(objects, target="red_cube"):
    candidates = [obj for obj in objects if object_id(obj) == target]
    if len(candidates) != 1:
        raise ValueError(f"expected one {target}, found {len(candidates)}")
    obj = candidates[0]
    if any(obj[k] is None for k in ("depth_m", "surface_table_m", "surface_pelvis_m")):
        raise ValueError("missing depth or table/robot calibration")
    if not np.isfinite(obj["depth_m"]) or not 0.25 <= obj["depth_m"] <= 1.2:
        raise ValueError("invalid depth")
    surface = np.array(obj["surface_pelvis_m"])
    # 限制在当前实验的右手工作区，拒绝桌面背景和离群深度。
    if not (0.02 < obj["surface_table_m"][2] < 0.16
            and 0.405 < surface[0] < 0.60 and -0.28 < surface[1] < 0.075
            and -0.015 < surface[2] < 0.125):
        raise ValueError("outside the tabletop reach region")
    # 圆柱比球和方块高，质心射线常落在侧面，额外预留 3 cm。
    return surface + HOVER_OFFSET + [0., 0., 0.03 if obj["shape"] == "cylinder" else 0.]


def visual_reach(robot, objects, app, dt, target="red_cube"):
    """先求解两段轨迹，再发关节目标。手会遮挡方块，使用伸手前的静止观测。"""
    try:
        goal = select_goal(objects, target)
    except ValueError as error:
        print(f"REACH skipped: {error}")
        return dict(status="skipped", reason=str(error))

    arm = robot.articulation
    indices = [robot.get_joint_index(name) for name, _, _ in CHAIN]
    waist_ids = [robot.get_joint_index(f"waist_{axis}_joint") for axis in ("yaw", "roll", "pitch")]
    finger_id = robot.get_joint_index("right_hand_middle_0_joint")

    ids = waist_ids + indices + [finger_id]

    def measure():
        angles = arm.get_dof_positions(dof_indices=ids).numpy()[0].astype(float)
        return angles[:3], angles[3:10], angles[10]

    waist, start, finger = measure()
    lower, upper = [limit.numpy()[0].copy() for limit in arm.get_dof_limits(dof_indices=indices)]
    initial = forward(waist, start, finger)[0]
    print(f"REACH start={initial.round(4)} goal={goal.round(4)} m (pelvis)")
    lifted = inverse(initial + [0., 0., 0.065], waist, start, finger, lower, upper)
    final = None if lifted is None else inverse(goal, waist, lifted, finger, lower, upper)
    if final is None:
        print("REACH skipped: no feasible IK solution")
        return dict(status="skipped", reason="IK failed", goal_m=goal.tolist())

    def move(q0, q1, seconds):
        # 三次平滑插值的峰值斜率为 1.5，位移较大时延长时间。
        seconds = max(seconds, 1.5 * np.max(np.abs(q1 - q0)) / MAX_SPEED)
        steps = int(np.ceil(seconds / dt))
        for step in range(1, steps + 1):
            t = step / steps
            target = q0 + (3*t*t - 2*t*t*t) * (q1 - q0)
            arm.set_dof_position_targets(positions=target[None, :], dof_indices=indices)
            app.update()

    move(start, lifted, 0.85)
    raised = forward(*measure())[0]
    print(f"REACH lifted={raised.round(4)} m")
    if np.linalg.norm(raised - initial - [0., 0., 0.065]) > 0.015:
        print("REACH stopped: lift did not track the planned motion")
        return dict(status="stopped", reason="lift failed", goal_m=goal.tolist())
    move(lifted, final, 1.45)

    # 保持目标角，检查最后 0.3 秒内的编码器估计值是否持续接近悬停点。
    errors = []
    for _ in range(max(1, round(0.5 / dt))):
        app.update()
        actual = forward(*measure())[0]
        errors.append(float(np.linalg.norm(actual - goal)))
    error = errors[-1]
    peak = max(errors[-max(1, round(0.3 / dt)):])
    status = "reached" if peak <= 0.01 else "missed"
    print(f"REACH {status}: FK={actual.round(4)} m, error={1000*error:.1f} mm, "
          f"hold max={1000*peak:.1f} mm")
    return dict(status=status, frame="pelvis", start_m=initial.tolist(),
                goal_m=goal.tolist(), measured_fk_m=actual.tolist(), error_m=error, hold_max_error_m=peak)
