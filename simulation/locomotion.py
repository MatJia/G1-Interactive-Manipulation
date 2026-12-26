"""G1-29 velocity v0 · Isaac Sim only. Unitree sources in THIRD_PARTY_NOTICES.md."""
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import yaml

from .unitree_motion import align
from .walk_skills import schedule, velocity

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "third_party/unitree_rl_lab"
WEIGHTS_SHA256 = "610c27e463a8f666aa50a06346678c00b4df3859f10b54bcc1f817c28251406f"



# G1 29 DOF mode 15 URDF 的四个足底碰撞球，单位为米。
SOLE = ((-.05, .025), (-.05, -.025), (.12, .03), (.12, -.03))


def configure_feet(stage, robot):
    """仅在行走场景的内存层匹配 Unitree 足底支撑范围，原始 USD 不变。"""
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics
    for side in ("left", "right"):
        path = f"{robot.prim_path}/{side}_ankle_roll_link"
        original = stage.GetPrimAtPath(path + "/collisions")
        if not original.IsValid():
            raise ValueError("Unexpected G1 foot geometry")
        original.SetActive(False)
        for i, (x, y) in enumerate(SOLE):
            sphere = UsdGeom.Sphere.Define(stage, path + f"/sole_{i}")
            sphere.CreateRadiusAttr(.005)
            sphere.AddTranslateOp().Set(Gf.Vec3d(x, y, -.03))
            sphere.CreatePurposeAttr("guide")
            UsdPhysics.CollisionAPI.Apply(sphere.GetPrim())
            PhysxSchema.PhysxCollisionAPI.Apply(sphere.GetPrim()).CreateContactOffsetAttr(.01)


def build_walk_grid(stage):
    """半米参考线，纯视觉，无碰撞。橙色短线标出起点的正前方。"""
    from pxr import Gf, UsdGeom
    root = "/World/WalkingGrid"
    UsdGeom.Xform.Define(stage, root)

    def stripe(name, xy, size, color):
        prim = UsdGeom.Cube.Define(stage, root + "/" + name)
        prim.CreateSizeAttr(1.0)
        prim.AddTranslateOp().Set(Gf.Vec3d(*xy, .001))
        prim.AddScaleOp().Set(Gf.Vec3f(*size, .001))
        prim.CreateDisplayColorAttr([color])

    for i in range(13):
        d = (i-6) * .5
        color = (.16, .24, .32) if i != 6 else (.04, .31, .52)
        stripe(f"X{i}", (0, d), (6., .008), color)
        stripe(f"Y{i}", (d, 0), (.008, 6.), color)
    stripe("Start", (.25, .025), (.45, .025), (.94, .31, .05))


def load_policy():
    model = (ASSETS / "policy.onnx").read_bytes()
    if hashlib.sha256(model).hexdigest() != WEIGHTS_SHA256:
        raise ValueError("Unexpected Unitree G1 velocity policy")
    cfg = yaml.safe_load((ASSETS / "deploy.yaml").read_text(encoding="utf-8"))
    if sorted(cfg["joint_ids_map"]) != list(range(29)) or cfg["step_dt"] != 0.02:
        raise ValueError("Expected G1-29 velocity v0 at 50 Hz")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
    if session.get_inputs()[0].shape != [1, 480] or session.get_outputs()[0].shape != [1, 29]:
        raise ValueError("Unexpected policy dimensions")
    return cfg, session


def rotation(quat):
    """IMU 的 wxyz 四元数转为骨盆相对水平参考系的朝向。"""
    w, x, y, z = np.asarray(quat, dtype=float)
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def sole_points(R, legs):
    """用 G1 标称腿长和编码器估计两脚底角点。只用于粗略里程反馈。"""
    x, y, z = np.eye(3)
    points = []
    for q, side in zip(legs.reshape(2, 6), (1, -1)):
        offsets = ((0, .064452*side, -.1027), (0, .052*side, -.030465),
                   (.025001, 0, -.12412), (-.078273, .0021489*side, -.17734),
                   (0, -.000094445*side, -.30001), (0, 0, -.017558))
        p, A = np.zeros(3), R
        for off, axis, bias, angle in zip(offsets, (y, x, z, y, y, x),
                                          (0, -.1749, 0, .1749, 0, 0), q):
            p += A @ off
            if bias:
                A = A @ cv2.Rodrigues(y*bias)[0]
            A = A @ cv2.Rodrigues(axis*angle)[0]
        points.extend(p + A @ [a, b, -.03] for a, b in SOLE)
    return np.array(points)


class ObservationHistory:
    """六项各自保留最近 5 帧，再按官方顺序合成 480 个浮点数。"""
    def __init__(self):
        self.buffers = None

    def push(self, gyro, gravity, command, q_rel, dq, previous):
        values = (0.2*gyro, gravity, command, q_rel, 0.05*dq, previous)
        if self.buffers is None:
            self.buffers = [np.tile(np.asarray(x, np.float32), (5, 1)) for x in values]
        for buf, value in zip(self.buffers, values):
            buf[:-1] = buf[1:]
            buf[-1] = value
        obs = np.concatenate([b.ravel() for b in self.buffers])[None, :]
        if obs.shape != (1, 480) or not np.isfinite(obs).all():
            raise ValueError("Invalid sensor data")
        return obs


class Walker:
    """一个实例只执行一次计划。站立和停步期间也持续推理。"""
    def __init__(self, robot, imu, plan):
        self.imu, self.a = imu, robot.articulation
        cfg, self.session = load_policy()
        body = align(self.a.dof_names)["body"]
        self.ids = [body[i] for i in cfg["joint_ids_map"]]
        self.legs = np.argsort(cfg["joint_ids_map"])[:12]
        self.rest = np.asarray(cfg["default_joint_pos"], np.float32)
        self.scale = np.asarray(cfg["actions"]["JointPositionAction"]["scale"], np.float32)
        self.history = ObservationHistory()
        self.previous = np.zeros(29, dtype=np.float32)
        self.stages = schedule(plan)
        self.stage = self.frame = self.steps = 0
        self.error = None
        self.time = None
        self.feet = None
        self.xy = np.zeros(2)
        self.yaw0 = None
        self.samples = []
        self.report = dict(status="running", policy="unitree_rl_lab/g1_29dof/velocity/v0",
                           policy_indices=self.ids, phases=[], max_tilt_deg=0.0)
        self.a.set_dof_gains([cfg["stiffness"]], [cfg["damping"]], dof_indices=body)
        self.a.set_dof_armatures([[0.01]*29], dof_indices=body)
        # 只在仿真初始化时加载训练初始关节角，之后只写驱动目标。
        self.a.set_dof_positions(self.rest[None], dof_indices=self.ids)
        self.a.set_dof_velocities(np.zeros((1, 29), np.float32), dof_indices=self.ids)
        self.a.set_dof_position_targets(self.rest[None], dof_indices=self.ids)

    def tick(self, dt, context):
        if self.error or self.stage == len(self.stages):
            return
        self.steps += 1
        if self.steps % 4:
            return
        try:
            self.control()
        except Exception as exc:
            # Kit 的回调异常不会自然传给主循环，必须显式停止和报告。
            self.error = exc

    def command_velocity(self, command, frame, remaining):
        return velocity(command, frame, remaining)

    def control(self):
        name, command, end = self.stages[self.stage]
        f = self.imu.get_data()
        t = float(f["time"])
        if t <= 0 or (self.time is not None and abs(t - self.time - .020) > .001):
            raise RuntimeError("IMU stale or control period changed")
        self.time = t
        quat = f["orientation"]
        if not abs(np.linalg.norm(quat) - 1) < .01:
            raise ValueError("Invalid IMU orientation")
        R = rotation(quat)
        tilt = math.degrees(math.acos(np.clip(R[2, 2], -1, 1)))
        self.report["max_tilt_deg"] = max(self.report["max_tilt_deg"], tilt)
        if tilt > 35:
            raise RuntimeError("Excessive pelvis tilt")
        q = self.a.get_dof_positions(dof_indices=self.ids).numpy()[0]
        dq = self.a.get_dof_velocities(dof_indices=self.ids).numpy()[0]
        obs = self.history.push(f["angular_velocity"], -R[2], self.command_velocity(command, len(self.samples), end - self.frame),
                                q - self.rest, dq, self.previous)
        self.previous = self.session.run(["actions"], {"obs": obs})[0][0]
        target = self.rest + self.scale * self.previous
        if not np.isfinite(target).all():
            raise ValueError("Non-finite policy output")
        self.a.set_dof_position_targets(target[None], dof_indices=self.ids)
        self.frame += 1
        self.measure(name, R, q[self.legs], dq[self.legs], self.frame == end)

    def measure(self, name, R, legs, rates, end):
        # 选两帧中平均高度最低的脚底角点，假设支撑点无滑移。
        points = sole_points(R, legs)
        if self.feet is not None:
            i = np.argmin((points + self.feet)[:, 2])
            self.xy += (self.feet[i] - points[i])[:2]
        self.feet = points
        yaw = math.atan2(R[1, 0], R[0, 0])
        if self.yaw0 is None:
            self.yaw0 = yaw
            print("WALK", name, flush=True)
        self.samples.append(float(np.max(np.abs(rates))))
        if not end:
            return
        c, s = math.cos(self.yaw0), math.sin(self.yaw0)
        dx, dy = np.array([[c, s], [-s, c]]) @ self.xy
        angle = math.degrees(math.remainder(yaw - self.yaw0, math.tau))
        item = dict(name=name, duration_s=len(self.samples)/50,
                    estimated_forward_m=round(float(dx), 4), estimated_left_m=round(float(dy), 4),
                    yaw_deg=round(angle, 2), final_leg_speed_rad_s=round(max(self.samples[-10:]), 3))
        print("WALK feedback", item, flush=True)
        self.report["phases"].append(item)
        if name in ("brake", "stop") and item["final_leg_speed_rad_s"] > 0.8:
            raise RuntimeError("Legs did not settle, cancelling remaining steps")
        self.xy.fill(0)
        self.samples.clear()
        self.yaw0 = yaw
        self.stage += 1
        if self.stage < len(self.stages):
            print("WALK", self.stages[self.stage][0], flush=True)


def check_motion(phases):
    """按本段起始朝向合并运动与制动的里程，确认主要方向。"""
    passed = True
    for phase, brake in zip(phases, phases[1:]):
        name = phase["name"]
        if name in ("stop", "settle", "brake"):
            continue
        theta = math.radians(phase["yaw_deg"])
        c, s = math.cos(theta), math.sin(theta)
        x, y = brake["estimated_forward_m"], brake["estimated_left_m"]
        dx = phase["estimated_forward_m"] + c*x - s*y
        dy = phase["estimated_left_m"] + s*x + c*y
        angle = phase["yaw_deg"] + brake["yaw_deg"]
        phase["direction_ok"] = {"forward": dx > .08, "backward": dx < -.08,
                                 "left": dy > .08, "right": dy < -.08,
                                 "turn_left": angle > 4., "turn_right": angle < -4.}[name]
        passed &= phase["direction_ok"]
    return passed


def drive_until(walker, app, stage):
    """只在行走时注册策略，退出或失败时归还关节控制权。"""
    from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager
    import isaacsim.core.experimental.utils.app as timeline

    uid = SimulationManager.register_callback(walker.tick, event=SimulationEvent.PHYSICS_POST_STEP)
    try:
        while walker.stage < stage:
            if not app.is_running() or not timeline.is_playing():
                raise RuntimeError("Window closed or simulation interrupted")
            app.update()
            if walker.error:
                raise walker.error
    finally:
        SimulationManager.deregister_callback(uid)


def run_walk(robot, imu, app, plan):
    path = ROOT / "outputs/walk/result.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {"status": "stopped"}
    try:
        walker = Walker(robot, imu, plan)
        report = walker.report
        drive_until(walker, app, len(walker.stages))
        report["status"] = "completed" if check_motion(report["phases"]) else "check_motion"
        return report
    except Exception as exc:
        report.update(status="stopped", reason=str(exc))
        raise
    finally:
        path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print("WALK", report["status"], path, flush=True)
