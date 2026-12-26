"""15. 单台 G1 仿真。速度策略走到桌前，视觉定位后用 Dex3 夹起方块。"""
import json
import math
import os
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import isaacsim.core.experimental.utils.app as timeline
from isaacsim.core.simulation_manager import SimulationManager as SM
from isaacsim.core.rendering_manager import ViewportManager

from .calibration import torso_to_pelvis
from .chat_bridge import publish
from .locomotion import Walker, drive_until, rotation, sole_points
from .pick_scene import EDGE
from .skill_api import SkillAPI, parse_task, preflight
from .pick_vision import locate
from .unitree_motion import align, URDF
from .vision import capture_frame
from third_party.unitree.arm_ik import ArmKinematics

ROOT = Path(__file__).resolve().parents[1] / "outputs" / "pickup"


class Route(Walker):
    """时间标定的 L 形平地路线，里程和转角在各段结束后独立检查。"""
    def __init__(self, robot, imu):
        super().__init__(robot, imu, [])
        # 每行写本段的控制帧数（50 Hz）。收步段仍用 Walker 检查双腿是否停稳。
        self.stages = []
        end = 0
        for name, command, frames in (
            ("settle", "stop", 50),
            ("first", "forward", 124),
            ("brake", "stop", 40),
            ("corner", "pivot", 202),
            ("brake", "stop", 31),
            ("second", "approach_table", 119),
            ("brake", "stop", 55),
        ):
            end += frames
            self.stages.append((name, command, end))

    def command_velocity(self, command, frame, remaining):
        if command == "approach_table":
            # 在第二段前进时略向右修正转身造成的侧移，沿用直行的起步、收步时间。
            return np.array([.48, -.04, 0.]) * min(1., (frame+1)/12, remaining/18)
        if command == "pivot":
            # 仅限本场景仿真。0.90 超出官方部署的 0.20 rad/s 指令范围。
            return np.array([.18, 0., .90])*min(1., (frame+1)/8, remaining/12)
        return super().command_velocity(command, frame, remaining)


def contact(block):
    # 仅记录接触冲量换算的法向力，未读取方块的模拟器位置。
    forces = block.get_contact_force_matrix(dt=.005).numpy()[0]
    f = np.linalg.norm(forces, axis=1)
    if len(f) != 7 or not np.isfinite(f).all():
        raise RuntimeError("Invalid contact report")
    return [round(float(v), 4) for v in (sum(f[:2]), sum(f[2:4]), sum(f[4:6]), f[6])]


def side_photo(folder, app, label, wide=False):
    """旁观镜头只保存验证画面，不输入给定位器或动作规划器。"""
    import omni.replicator.core as rep
    pos, look, lens = ((2.60, .14, .81), (.87, 1.04, .55), 23) if wide else (
        (2.02, 1.04, .65), (1.05, 1.22, .52), 40)
    if label == "standing":
        look, lens = (.87, 1.04, .74), 17
    cam = rep.create.camera(position=pos, look_at=look, clipping_range=(.01, 15.), focal_length=lens)
    product = rep.create.render_product(cam, (960, 660))
    color = rep.AnnotatorRegistry.get_annotator("rgb")
    color.attach([product])
    try:
        for _ in range(14):
            app.update()
        Image.fromarray(color.get_data()[..., :3].copy()).save(folder / (label + ".png"))
    finally:
        color.detach()
        product.destroy()


def run_pick(robot, imu, sensor, block, app, chat=False, *, actions=None, planner=None):
    folder = ROOT / uuid.uuid4().hex
    folder.mkdir(parents=True)
    mode = "chat" if chat else "vlm" if planner else "local"
    report = {"scene": "shelf", "mode": mode, "status": "running", "steps": []}
    print("PICK folder", folder, flush=True)
    if actions is None:
        _, actions = parse_task("6")

    if not planner:
        actions = preflight("shelf", actions)

    def confirm(name):
        if chat:
            token = uuid.uuid4().hex
            request = folder / "pending.json"
            reply = folder / (token + ".json")
            publish(request, dict(id=token, step=name, image=name+".png", expires=time.time()+300))
            print("PICK waiting", name, token, flush=True)
            start = time.monotonic()
            gui = os.environ.get('G1_HEADLESS') != '1'
            if gui:
                timeline.pause()
            try:
                while not reply.exists():
                    if not app.is_running() or time.monotonic()-start > 300:
                        raise RuntimeError("Chat cancelled or timed out")
                    if gui:
                        app.update()
                    time.sleep(.05)
                if json.loads(reply.read_text(encoding="utf-8-sig")) != {"id": token, "skill": name}:
                    raise RuntimeError("Stopped by chat or mismatched action")
            finally:
                request.unlink(missing_ok=True)
                if gui and app.is_running():
                    timeline.play()

    try:
        handlers, camera = shelf_handlers(robot, imu, sensor, block, app, folder, report)
        api = SkillAPI("shelf", handlers)
        report["results"] = api.results
        report["steps"] = api.history
        for i in range(16):
            choices = api.allowed()
            if planner:
                feedback = json.dumps(dict(allowed=choices, completed=api.history,
                                           previous=api.results[-1] if api.results else None))
                call = planner(camera(), feedback)
            else:
                call = actions[i]
            if not isinstance(call, dict) or call.get("skill") not in choices:
                raise ValueError(f"Expected one of {choices}")
            name = call["skill"]
            Image.fromarray(camera()).save(folder / (name + ".png"))
            publish(folder / "result.json", report)
            confirm(name)
            api.dispatch(call)
            print("PICK", name, flush=True)
            if name == "stop":
                report.update(status="stopped", reason="Requested stop")
                break
            if name == "done":
                report["status"] = "returned" if "stand_up" in api.history else "lifted"
                break
        else:
            raise RuntimeError("Action limit reached")
    except Exception as exc:
        report.update(status="stopped", reason=str(exc))
        raise
    finally:
        publish(folder / "result.json", report)
        print("PICK result", report["status"], report.get("reason", ""), flush=True)
    return report


def shelf_handlers(robot, imu, sensor, block, app, folder, report):
    """每次创建一个独立动作会话。当前图像、相对目标和关节控制权仅在本次有效。"""
    route = Route(robot, imu)
    report["route"] = route.report["phases"]
    report["walk_wall_s"] = {}

    def advance(index):
        started = time.perf_counter()
        name = route.stages[route.stage][0]
        drive_until(route, app, index)
        report["walk_wall_s"][name] = round(time.perf_counter()-started, 3)
        if index == 1:
            return
        step, brake = report["route"][-2:]
        distance = step["estimated_forward_m"] + brake["estimated_forward_m"]
        angle = step["yaw_deg"] + brake["yaw_deg"]
        if index == 5 and abs(angle-90) > 6:
            raise RuntimeError("Turn outside tolerance")
        if index != 5 and abs(distance-1.) > .06:
            raise RuntimeError("Distance outside tolerance")
        return dict(estimated_forward_m=distance, yaw_deg=angle)

    advance(1)
    picture = initial = center = standing = ready = None

    def camera():
        return sensor[1].get_data()[..., :3].copy() if picture is None else picture

    a = robot.articulation
    ids = align(a.dof_names)
    body, hand = ids["body"], ids["right"]
    arm = body[22:]
    # USD 的末段比 URDF 短 5 mm，已包含在工具点的 X 偏移中。
    model = ArmKinematics("right", (.122, .081, 0), urdf=URDF)

    def read(ix):
        return a.get_dof_positions(dof_indices=ix).numpy()[0].astype(float)

    def move(ix, goal, n):
        q = read(ix)
        goal = np.array(goal)
        lo, hi = [v.numpy()[0] for v in a.get_dof_limits(dof_indices=ix)]
        if not np.all((lo <= goal) & (goal <= hi)):
            raise ValueError("Joint limit")
        for i in range(1, n+1):
            if not app.is_running() or not timeline.is_playing():
                raise RuntimeError("Motion interrupted")
            u = i/n
            a.set_dof_position_targets((q+(goal-q)*u*u*(3-2*u))[None], dof_indices=ix)
            SM.step(steps=4)
            # 每两次插值就显示一次，减少下蹲和伸手时的画面跳动。
            if i % 2 == 0:
                app.update()
        SM.step(steps=55)
        if rotation(imu.get_data()["orientation"])[2, 2] < .8:
            raise RuntimeError("Lost balance")

    def pose():
        q = read(body)
        R = rotation(imu.get_data()["orientation"])
        yaw = math.atan2(R[1, 0], R[0, 0])
        R = cv2.Rodrigues(np.array([0., 0., -yaw]))[0] @ R
        foot = sole_points(R, q[:12]).mean(0) - [.035, 0, .005]
        return q, R, foot

    def frame():
        for _ in range(6):
            app.update()
        return capture_frame(sensor, app)

    def arm_base():
        q, R, foot = pose()
        T, o = torso_to_pelvis(q[12:15])
        return R @ T, R @ o - foot

    def tcp():
        B, origin = arm_base()
        return origin + B @ model.fk(read(arm))[0]

    def reach(point, n):
        B, origin = arm_base()
        ori = cv2.Rodrigues(np.array([-np.pi/2, 0., 0.]))[0]
        goal, e, ang = model.ik(B.T @ (point-origin), B.T @ ori, read(arm), iters=100)
        if not (e < .002 and ang < .02):
            raise RuntimeError("IK failed")
        move(arm, goal, n)
        if np.linalg.norm(tcp()-point) > .018:
            raise RuntimeError("Wrist tracking error")

    def arrive():
        nonlocal picture, standing
        feedback = advance(7)
        ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=[2.55, .12, .81], target=[.87, 1.04, .58])
        # 用实测姿态从动态步态过渡到双脚支撑。腰俯仰带动固定头部相机。
        q = read(body)
        a.set_dof_gains([[2700]*15+[700]*14], [[85]*15+[24]*14], dof_indices=body)
        a.set_dof_position_targets(q[None], dof_indices=body)
        standing = q
        picture = frame()[0]
        return feedback

    def look_down():
        nonlocal initial, picture
        move(body[12:15], [0, 0, .22], 45)
        rgb, depth = frame()
        initial = locate(rgb, depth, *pose(), EDGE)
        report["observed_m"] = initial.tolist()
        picture = rgb
        return {"observed_m": initial.tolist()}

    def squat():
        nonlocal center, picture, ready
        end = read(body)
        for j in (0, 6):
            end[j:j+6] = [-1.52, 0, 0, 1.94, -.72, 0]
        end[12:15] = [0, 0, .46]
        end[15:22] = [.3, .27, 0, .87, 0, 0, 0]
        end[22:] = [0, -.63, 0, .20, -1.1, 0, 0]
        move(body, end, 120)
        rgb, depth = frame()
        updated = locate(rgb, depth, *pose(), EDGE, previous=initial)
        # 站立时顶面完整，俯身后侧面更清晰。保留首次高度，用近景更新水平位置。
        center = np.array([updated[0], updated[1], initial[2]])
        report["crouched_m"] = updated.tolist()
        report["grasp_center_m"] = center.tolist()
        picture, ready = rgb, end[22:].copy()
        return {"grasp_center_m": center.tolist()}

    def approach():
        nonlocal picture
        move(arm, [.45, -.72, 0, .05, -1.1, 0, 0], 30)
        reach(np.array([.18, -.285, .549]), 45)
        move(hand, [0, .32, -.18, .17, .72, .17, .72], 30)
        reach(center + [0, 0, .084], 65)
        picture = frame()[0]
        return {"tcp_m": tcp().tolist()}

    def lower():
        nonlocal picture
        reach(center + [0, 0, .001], 65)
        picture = frame()[0]
        return {"tcp_m": tcp().tolist()}

    def pinch():
        nonlocal picture
        side_photo(folder, app, "aligned")
        move(hand, [0, -.13, -.18, .78, 1., .78, 1.], 45)
        rgb, _ = frame()
        side_photo(folder, app, "before_lift")
        report["contact_order"] = ["thumb_N", "middle_N", "index_N", "shelf_N"]
        SM.step(steps=4)
        forces = contact(block)
        print("PICK forces", forces, flush=True)
        report["before_lift_N"] = forces
        if min(forces[:3]) < .1 or forces[3] < .1:
            raise RuntimeError("No secure three-finger contact")
        picture = rgb
        return {"contact_N": forces}

    def lift():
        nonlocal picture
        start = tcp()
        reach(start + [0, 0, .065], 65)
        frame()
        samples = []
        for _ in range(20):
            SM.step(steps=20)
            samples.append(contact(block))
        report["hold_2s_N"] = samples
        report["hand_rise_m"] = float(tcp()[2]-start[2])
        side_photo(folder, app, "lifted")
        side_photo(folder, app, "overview", wide=True)
        if report["hand_rise_m"] < .04 or any(min(f[:3]) < .1 or f[3] > .01 for f in samples):
            raise RuntimeError("Lift not sustained")
        picture = frame()[0]
        return {"hand_rise_m": report["hand_rise_m"], "hold_samples": len(samples)}

    def place():
        nonlocal picture
        if min(contact(block)[:3]) < .1:
            raise RuntimeError("Grasp lost before placement")
        # 夹取时方块会在指间轻微滑动，逐毫米下降，确认搁板受力后才能张手。
        reach(center + [0, 0, .003], 65)
        for attempt in range(7):
            SM.step(steps=8)
            forces = contact(block)
            print("PICK placement", forces, tcp(), flush=True)
            if forces[3] >= .1:
                break
            if min(forces[:3]) < .1:
                raise RuntimeError("Grip lost on descent")
            if attempt < 6:
                reach(tcp() - [0, 0, .002], 8)
        else:
            raise RuntimeError("Shelf support not confirmed")
        picture = frame()[0]
        side_photo(folder, app, "supported")
        return {"contact_N": forces}

    def release():
        nonlocal picture
        move(hand, [0, .55, -.15, .08, .60, .08, .60], 50)
        picture = frame()[0]
        SM.step(steps=8)
        forces = contact(block)
        print("PICK released", forces, flush=True)
        if max(forces[:3]) > .1:
            raise RuntimeError("Finger contact after release")
        return {"contact_N": forces}

    def retreat():
        nonlocal picture
        reach(center + [0, 0, .084], 65)
        reach(np.array([.18, -.285, .549]), 65)
        move(arm, ready, 45)
        picture = frame()[0]
        side_photo(folder, app, "released")
        return {"tcp_m": tcp().tolist()}

    def stand_up():
        nonlocal picture
        # 空手返回初始姿态，再次独立用头部相机验证方块仍在原搁板。
        move(body, standing, 150)
        rgb, depth = frame()
        picture = rgb
        restored = locate(rgb, depth, *pose(), EDGE)
        error = float(np.linalg.norm(restored-initial))
        report["return_error_m"] = error
        print("PICK return", restored, error, flush=True)
        if error > .05 or rotation(imu.get_data()["orientation"])[2, 2] < .97:
            raise RuntimeError("Placement or standing verification failed")
        side_photo(folder, app, "standing", wide=True)
        return {"return_error_m": error}

    return {
        "forward_1": lambda: advance(3), "turn_left": lambda: advance(5),
        "forward_2": arrive, "look_down": look_down, "squat": squat,
        "approach": approach, "lower": lower, "pinch": pinch, "lift": lift,
        "place": place, "release": release, "retreat": retreat, "stand_up": stand_up,
    }, camera
