"""05–06. 读取正运动学结果，用微分逆运动学让 G1 右腕到达目标点。"""
import numpy as np
from pxr import Gf, UsdGeom
from isaacsim.core.simulation_manager import SimulationManager

# 世界坐标，单位 m。以后视觉模块只需从这两个名字里选择一个。
TARGETS = {
    "red": (0.35, -0.20, 1.10),
    "blue": (0.24, -0.31, 1.00),
}
JOINTS = ("right_shoulder_pitch_joint", "right_shoulder_roll_joint",
          "right_shoulder_yaw_joint", "right_elbow_joint")
WRIST = "right_wrist_yaw_link"


def show_targets(stage):
    """两个可见的标记球，不参与碰撞。"""
    colors = {"red": (1.0, 0.01, 0.01), "blue": (0.01, 0.08, 1.0)}
    for name, xyz in TARGETS.items():
        ball = UsdGeom.Sphere.Define(stage, f"/World/Targets/{name}")
        ball.CreateRadiusAttr(0.018)
        ball.AddTranslateOp().Set(Gf.Vec3d(*xyz))
        ball.CreateDisplayColorAttr([colors[name]])


def wrist_xyz(wrist):
    """FK 结果由仿真器提供，读出当前右腕原点在世界坐标系中的位置。"""
    return wrist.get_world_poses()[0].numpy()[0].copy()


def ik_step(J, dx):
    """微分 IK。用阻尼最小二乘把右腕期望位移转换成四个关节的角度增量。"""
    damping = 0.04
    return J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(3), dx)


def reach_target(robot, wrist, target_id, app):
    goal = np.array(TARGETS[target_id])
    arm = robot.articulation
    ids = [robot.get_joint_index(name) for name in JOINTS]
    link = arm.link_names.index(WRIST)
    # 这台 G1 的骨盆能自由移动。雅可比矩阵前 6 列是基座，之后才是关节。
    if arm.jacobian_matrix_shape != (arm.num_links, 6, arm.num_dofs + 6):
        raise ValueError("Expected the floating-base G1 model")
    columns = np.array(ids) + 6
    q_cmd = arm.get_dof_positions(dof_indices=ids).numpy()[0].copy()
    lower, upper = [a.numpy()[0].copy() for a in arm.get_dof_limits(dof_indices=ids)]
    start = wrist_xyz(wrist)
    print(f"FK start (m)={start.round(4)}   goal={target_id} {goal}")

    dt = SimulationManager.get_physics_dt()
    move_steps = round(2.0 / dt)
    hold_steps = round(0.3 / dt)
    tolerance_mm = 5.0
    errors = []
    previous = start
    last_error = np.zeros(3)
    for step in range(1, move_steps + round(1.5 / dt) + 1):
        # 前两秒沿直线平滑移动参考点，随后保持目标不动。
        u = min(1.0, step / move_steps)
        reference = start + (goal - start) * (10*u**3 - 15*u**4 + 6*u**5)
        # 参考点的位移，加上跟踪误差和误差变化量的修正。
        error = previous - wrist_xyz(wrist)
        dx = (reference - previous) + 3.0 * dt * error + 0.45 * (error - last_error)
        last_error = error
        previous = reference
        jacobians = arm.get_jacobian_matrices().numpy()
        J = jacobians[0, link, :3, :][:, columns]  # xyz 三行，肩和肘四列
        dq = ik_step(J, dx)
        # 将各关节的指令速度限制在 1.5 rad/s 内。
        dq = np.clip(dq, -1.5 * dt, 1.5 * dt)
        q_cmd = np.clip(q_cmd + dq, lower, upper)
        arm.set_dof_position_targets(positions=q_cmd[None, :], dof_indices=ids)
        app.update()

        actual = wrist_xyz(wrist)
        distance_mm = np.linalg.norm(goal - actual) * 1000
        if step % round(0.5 / dt) == 0:
            print(f"IK t={step*dt:.2f}s  xyz={actual.round(4)}  error={distance_mm:.2f} mm")
        if step > move_steps:
            errors.append(distance_mm)
            if len(errors) >= hold_steps and max(errors[-hold_steps:]) <= tolerance_mm:
                break

    peak = max(errors[-hold_steps:])
    status = "PASS" if peak <= tolerance_mm else "TIMEOUT"
    print(f"IK {status}  {target_id}  final={actual.round(4)}  error={distance_mm:.2f} mm  "
          f"last 0.3s max={peak:.2f} mm")
    return status == "PASS"
