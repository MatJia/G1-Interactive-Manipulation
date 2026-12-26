"""把已初始化的 Isaac 组件绑定到 SkillAPI。相机像素和关节对象不进入 JSON。"""
import uuid
from functools import partial
from pathlib import Path

from .chat_bridge import publish
from .skill_api import SkillAPI, WALK, preflight

ROOT = Path(__file__).resolve().parents[1] / "outputs"


def save_run(report):
    path = ROOT / "skills" / (uuid.uuid4().hex + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    publish(path, report)
    return path


def execute(api, actions):
    """先验证整个计划，任何执行失败都会停止本次会话并保存报告。"""
    plan = preflight(api.scene, actions)
    report = dict(scene=api.scene, steps=api.history, results=api.results, status="running")
    try:
        for call in plan:
            result = api.dispatch(call)
            print("SKILL", result["skill"], result["status"], flush=True)
        report["status"] = "completed" if api.history[-1] == "done" else "stopped"
        return report
    except Exception as exc:
        report.update(status="stopped", reason=str(exc))
        raise
    finally:
        path = save_run(report)
        print("SKILL result", report["status"], path, flush=True)


def desk_api(skills):
    images = {}

    def observe():
        rgb, objects = skills.observe()
        images.update(rgb=rgb, objects=objects)
        return {"objects": objects, "table_rms_px": getattr(skills, "table_rms_px", None)}

    def reach_object(target):
        result, after = skills.reach_object(target, images["objects"])
        images.update(rgb=after, reach=result)
        if result["status"] != "reached":
            raise RuntimeError(result.get("reason", result["status"]))
        return result

    return SkillAPI("desk", dict(observe=observe, reach_object=reach_object)), images


def arms_api(robot, app, dt, raise_hand, elbow):
    from .unitree_motion import UnitreeMotion, run_unitree_demo

    motion = UnitreeMotion(robot, app, dt)

    def verified(result, tolerance):
        if result["max_error_rad"] > tolerance:
            raise RuntimeError("Joint tracking failed")
        return result

    def hand(side, closure):
        return verified(motion.hand(side, closure), .05)

    def move_arms(delta_m):
        _, goal = motion.plan_arms(delta_m)
        return verified(motion.move(motion.ids["body"][15:], goal, 1.5), .03)

    def read_joints():
        return {group: motion.read(ids).tolist() for group, ids in motion.ids.items()}

    return SkillAPI("arms", dict(read_joints=read_joints, hand=hand, move_arms=move_arms, raise_hand=raise_hand,
                                  elbow=elbow, arm_demo=partial(run_unitree_demo, robot, app, dt)))


def targets_api(robot, wrist, app):
    # 历史微分 IK 教学场景，独立于真实视觉任务和模型。
    from .reach import reach_target

    def hit(target):
        if not reach_target(robot, wrist, target, app):
            raise RuntimeError("Wrist target timed out")
        return {"target": target}

    return SkillAPI("targets", {"reach_target": hit})


def walking_api(robot, imu, app):
    from .locomotion import Walker, check_motion, drive_until
    from .walk_skills import schedule

    # 沿用同一份策略历史，连续动作之间不重置身体或关节。
    walker = None

    def run(name, seconds):
        nonlocal walker
        if walker is None:
            walker = Walker(robot, imu, [])
        start = len(walker.report["phases"])
        command = "stop" if name == "stop_walking" else name
        stages = schedule([(command, seconds)])
        offset = walker.stages[-1][2] - stages[0][2]
        walker.stages.extend((key, cmd, end+offset) for key, cmd, end in stages[1:])
        drive_until(walker, app, len(walker.stages))
        phases = walker.report["phases"][start:]
        ok = check_motion(phases)
        walker.report["status"] = "completed" if ok else "check_motion"
        path = ROOT / "walk" / "result.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        publish(path, walker.report)
        if not ok:
            raise RuntimeError("Insufficient movement in requested direction")
        return {"phases": phases, "max_tilt_deg": walker.report["max_tilt_deg"]}

    return SkillAPI("walk", {key: partial(run, key) for key in WALK})


def navigation_api(robot, imu, app):
    from .navigation import navigate

    return SkillAPI("navigation", {"navigate": partial(navigate, robot, imu, app)})
