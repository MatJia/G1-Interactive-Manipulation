"""10. G1 右臂运动学。单位为米和弧度，只依赖标称结构和关节角。"""
import cv2
import numpy as np

from .calibration import torso_to_pelvis

# 当前 G1 USD 模型中从躯干到右腕的固定关节安装参数，不含任何世界位姿。
# 关节名、父连杆系中的偏移、转轴。肩部还有两个固定安装倾角。
CHAIN = [
    ("right_shoulder_pitch_joint", (0.0039563, -0.10021, 0.24778), "Y"),
    ("right_shoulder_roll_joint",  (0, -0.038, -0.013831), "X"),
    ("right_shoulder_yaw_joint",   (0, -0.00624, -0.1032), "Z"),
    ("right_elbow_joint",          (0.015783, 0, -0.080518), "Y"),
    ("right_wrist_roll_joint",     (0.1, -0.00188791, -0.01), "X"),
    ("right_wrist_pitch_joint",    (0.038, 0, 0), "Y"),
    ("right_wrist_yaw_joint",      (0.046, 0, 0), "Z"),
]
AXIS = dict(zip("XYZ", np.eye(3)))


def rotation(axis, angle):
    return cv2.Rodrigues(AXIS[axis] * angle)[0]


def forward(waist, q, middle):
    """正运动学。返回骨盆系下的中指末节关节点、手的朝向和几何雅可比。"""
    R, p = torso_to_pelvis(waist)
    origins, axes = [], []
    for i, ((_, offset, axis), angle) in enumerate(zip(CHAIN, q, strict=True)):
        p = p + R @ offset
        if i == 0:
            R = R @ rotation("Z", 0.0002) @ rotation("X", -0.27931)
        elif i == 1:
            R = R @ rotation("X", 0.27925)
        origins.append(p)
        axes.append(R @ AXIS[axis])
        R = R @ rotation(axis, angle)

    # 腕部 -> 掌根 -> 中指根关节 -> 中指末节关节。末节本身的转角不改变其轴心。
    base = p + R @ [0.041501, -0.002992, -0.002727] + R @ [0.077699, -0.001579, -0.028506]
    point = base + R @ rotation("Z", middle) @ [0.0458, 0, 0]
    linear = np.cross(axes, point - origins).T
    return point, R, np.vstack((linear, np.array(axes).T))


def inverse(goal, waist, seed, middle, lower, upper):
    """阻尼最小二乘 IK。手指朝前，掌面保持竖直，七个角度均受关节限位约束。"""
    q = seed.copy()
    for _ in range(60):
        point, R, J = forward(waist, q, middle)
        dp = goal - point
        dr = cv2.Rodrigues(R.T)[0].ravel()  # 目标朝向为单位阵
        if np.linalg.norm(dp) < 0.001 and np.linalg.norm(dr) < 0.015:
            return q
        # 旋转误差按 12 cm 力臂折算到米，阻尼项缓解奇异姿态下的数值问题。
        J[3:] *= 0.12
        error = np.r_[dp, 0.12 * dr]
        dq = J.T @ np.linalg.solve(J @ J.T + 0.02**2 * np.eye(6), error)
        q = np.clip(q + np.clip(dq, -0.12, 0.12), lower, upper)
    return None
