# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified 2026-12-26. Adapted G1 joint order, Dex3 posture and TCP from
# unitree_sim_isaaclab e805fe11. Replaced DDS/keyboard with named Isaac drives,
# interpolation, limits and encoder checks. See THIRD_PARTY_NOTICES.md.
"""13. Unitree G1-29 + 两只 Dex3。仅用于单机器人 Isaac Sim 仿真。"""
import json
import math
from pathlib import Path

SIDES = ("left", "right")
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
       "wrist_roll", "wrist_pitch", "wrist_yaw")
FINGERS = ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")
BODY = ([f"{s}_{j}_joint" for s in SIDES for j in LEG]
        + [f"waist_{a}_joint" for a in ("yaw", "roll", "pitch")]
        + [f"{s}_{j}_joint" for s in SIDES for j in ARM])
CHANNELS = {"body": BODY, **{s: [f"{s}_hand_{j}_joint" for j in FINGERS] for s in SIDES}}
DEX3_CLOSED = {
    "left": [0.0, 0.5, 1.2, -1.0, -1.2, -1.0, -1.2],
    "right": [0.0, -0.5, -1.2, 1.0, 1.2, 1.0, 1.2],
}
ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / "third_party/unitree/g1_arms.urdf"


def align(names):
    """三个独立的 Unitree 通道。body[15:29] 为双臂，每只手从 0 重新编号。"""
    lookup = {name: i for i, name in enumerate(names)}
    expected = {n for group in CHANNELS.values() for n in group}
    if len(names) != 43 or len(lookup) != 43 or set(lookup) != expected:
        raise ValueError(f"Expected G1-29 + 2 Dex3 hands, missing={sorted(expected - set(lookup))}, "
                         f"unexpected={sorted(set(lookup) - expected)}, count={len(names)}")
    return {key: [lookup[n] for n in group] for key, group in CHANNELS.items()}


def dex3_target(side, closure):
    """0 张开，1 空握。只表示目标角，不推断抓取是否成功。"""
    if side not in SIDES or not 0 <= closure <= 1:
        raise ValueError("Use left/right and a closure in [0, 1]")
    return [closure * angle for angle in DEX3_CLOSED[side]]


class UnitreeMotion:
    def __init__(self, robot, app, dt):
        self.a, self.app, self.dt = robot.articulation, app, dt
        if not self.a.is_physics_tensor_entity_valid() or self.a.num_dofs != 43:
            raise RuntimeError("Start physics with a G1-29 and two Dex3 hands")
        self.ids = align(self.a.dof_names)

    def read(self, ids):
        import numpy as np
        q = self.a.get_dof_positions(dof_indices=ids).numpy()
        if q.shape != (1, len(ids)) or not np.isfinite(q).all():
            raise RuntimeError("Invalid encoder data or multiple robots")
        return q[0].astype(float)

    def move(self, ids, target, seconds):
        """从编码器读数开始，平滑写入选中列，返回稳定后的角度误差。"""
        import numpy as np
        q = self.read(ids)
        goal = np.asarray(target, dtype=float)
        lo, hi = [v.numpy()[0] for v in self.a.get_dof_limits(dof_indices=ids)]
        if (goal.shape != q.shape or not np.isfinite(goal).all()
                or not np.all((lo <= goal) & (goal <= hi))):
            raise ValueError("Invalid or out-of-range joint target")
        start = np.clip(q, lo, hi)  # 物理求解器的零点可能略过限位
        steps = max(1, math.ceil(seconds / self.dt))
        for k in range(1, steps + 1):
            if not self.app.is_running():
                raise RuntimeError("Window closed")
            t = k / steps
            row = start + (goal - start) * (t * t * (3 - 2*t))
            self.a.set_dof_position_targets(positions=row[None, :], dof_indices=ids)
            self.app.update()
        for _ in range(math.ceil(0.35 / self.dt)):
            self.app.update()
        actual = self.read(ids)
        error = float(np.max(np.abs(actual - goal)))
        return dict(max_error_rad=error, target_rad=goal.tolist(), measured_rad=actual.tolist())

    def hand(self, side, closure):
        sides = SIDES if side == "both" else (side,)
        goal = [v for s in sides for v in dex3_target(s, closure)]
        return self.move([i for s in sides for i in self.ids[s]], goal, 1.0)

    def plan_arms(self, delta_m):
        """躯干系平移，保持双腕朝向。先解两侧，任一失败都不下发。"""
        import numpy as np
        from third_party.unitree.arm_ik import ArmKinematics

        start = self.read(self.ids["body"][15:])
        goal = []
        for i, side in enumerate(SIDES):
            arm = ArmKinematics(side, (0.10, 0, 0), urdf=URDF)
            if arm.names != BODY[15+7*i:22+7*i]:
                raise ValueError("URDF arm order mismatch")
            q = start[7*i:7*i+7]
            p, rotation = arm.fk(q)
            solution, ep, er = arm.ik(p + np.asarray(delta_m), rotation, q, iters=60)
            if not (ep < 0.001 and er < 0.01):
                raise ValueError(f"{side} arm IK failed: {ep:.5f} m, {er:.5f} rad")
            goal.extend(solution)
        return start, goal


def run_unitree_demo(robot, app, dt):
    """不连接 DDS，不读物体真值，不调用 VLM。实验结果单独存档。"""
    motion = UnitreeMotion(robot, app, dt)
    report = dict(status="stopped", indices=motion.ids, steps={})
    output = ROOT / "outputs/unitree/demo.json"
    output.parent.mkdir(exist_ok=True, parents=True)

    def record(name, result, tolerance):
        report["steps"][name] = result
        error = result["max_error_rad"]
        print(f"UNITREE {name} max error = {error:.5f} rad", flush=True)
        if error > tolerance:
            raise RuntimeError(f"{name} exceeded {tolerance} rad")

    try:
        ids = motion.ids["body"][15:]
        start, goal = motion.plan_arms([0.06, 0, 0.10])
        record("raise", motion.move(ids, goal, 1.5), 0.03)
        record("close", motion.hand("both", 1.0), 0.05)
        record("open", motion.hand("both", 0.0), 0.05)
        record("return", motion.move(ids, start, 1.5), 0.03)
        report["status"] = "passed"
        return report
    except (RuntimeError, ValueError) as exc:
        report["reason"] = str(exc)
        raise
    finally:
        output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print("UNITREE", report["status"], output, flush=True)
