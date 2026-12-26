"""场景受限的 G1 技能入口。标准库即可检查 JSON，无需启动 Isaac。"""
import json
import math
import time

from .walk_skills import COMMANDS

TARGETS = ("yellow_ball", "red_cube", "blue_cylinder")
PICK = ("forward_1", "turn_left", "forward_2", "look_down", "squat",
        "approach", "lower", "pinch", "lift")
RETURN = ("place", "release", "retreat", "stand_up")
WALK = tuple("stop_walking" if key == "stop" else key for key in COMMANDS)
SCENES = {
    "desk": ("observe", "reach_object"),
    "arms": ("hand", "move_arms", "arm_demo", "raise_hand", "elbow", "read_joints"),
    "targets": ("reach_target",),
    "walk": WALK,
    "navigation": ("navigate",),
    "shelf": PICK + RETURN,
}
TERMINAL = ("done", "stop")


def available(scene, completed=()):
    if scene not in SCENES:
        raise ValueError("Unknown scene")
    if completed and completed[-1] in TERMINAL:
        return ()
    if scene == "shelf":
        # 只允许在已验证的稳定姿态结束任务。随时允许停止。
        path = PICK + RETURN
        end = ("done",) if len(completed) in (len(PICK), len(path)) else ()
        return path[len(completed):len(completed)+1] + end + ("stop",)
    if scene == "desk":
        if not completed:
            return ("observe", "stop")
        if completed[-1] == "reach_object":
            return TERMINAL
        retry = ("observe",) if len(completed) == 1 else ()
        return retry + ("reach_object",) + TERMINAL
    if (scene == "navigation" and completed) or len(completed) >= 8:
        return TERMINAL
    return SCENES[scene] + (TERMINAL if completed else ("stop",))


def _number(value, low, high):
    if type(value) not in (int, float) or not low <= value <= high or not math.isfinite(value):
        raise ValueError(f"Expected finite number in [{low}, {high}]")
    return value


def check_action(scene, action):
    if not isinstance(action, dict) or type(action.get("skill")) is not str:
        raise ValueError("Expected a skill object")
    name = action["skill"]
    if scene not in SCENES or name not in SCENES[scene] + TERMINAL:
        raise ValueError(f"Unknown skill for {scene}")
    args = {k: v for k, v in action.items() if k != "skill"}
    if scene == "walk" and name in WALK:
        args.setdefault("seconds", 1.5 if name == "stop_walking" else 2.)
        if set(args) != {"seconds"}:
            raise ValueError("Only seconds is supported")
        _number(args["seconds"], .5, 6.)
    elif name == "navigate":
        if args:
            goal = args.get("goal_m")
            if set(args) != {"goal_m"} or type(goal) is not list or len(goal) != 2:
                raise ValueError("Expected [x,y] in metres")
            _number(goal[0], .3, 2.4)
            _number(goal[1], -1.5, 1.5)
            if any(abs(10*v-round(10*v)) > 1e-6 for v in goal):
                raise ValueError("Goal must be on the 0.1 m grid")
    elif name == "reach_target":
        if set(args) != {"target"} or args["target"] not in ("red", "blue"):
            raise ValueError("Expected red or blue marker")
    elif name == "reach_object":
        if set(args) != {"target"} or args["target"] not in TARGETS:
            raise ValueError("Invalid reach target")
    elif name == "hand":
        if set(args) != {"side", "closure"} or args["side"] not in ("left", "right", "both"):
            raise ValueError("Expected side and closure")
        _number(args["closure"], 0, 1)
    elif name == "move_arms":
        delta = args.get("delta_m")
        if set(args) != {"delta_m"} or type(delta) is not list or len(delta) != 3:
            raise ValueError("Expected three offsets in metres")
        for v in delta:
            _number(v, -.12, .12)
    elif args:
        raise ValueError("Unexpected arguments")
    return {"skill": name, **args}


def preflight(scene, actions):
    if not isinstance(actions, list) or not 1 <= len(actions) <= 16:
        raise ValueError("Expected 1–16 actions")
    history, plan = [], []
    for item in actions:
        call = check_action(scene, item)
        if call["skill"] not in available(scene, history):
            raise ValueError(f"Cannot run {call['skill']} after {history}")
        history.append(call["skill"])
        plan.append(call)
    if history[-1] not in TERMINAL:
        if "done" not in available(scene, history):
            raise ValueError("Incomplete plan")
        plan.append({"skill": "done"})
    return plan


def parse_task(task):
    """终端直接粘贴 JSON。整个计划先校验，再启动仿真。"""
    if task == "7":
        return "navigation", [{"skill": "navigate"}, {"skill": "done"}]
    if task in ("6", "6 chat", "8", "8 chat"):
        names = PICK + (RETURN if task.startswith("8") else ()) + ("done",)
        return "shelf", [{"skill": n} for n in names]
    obj = json.loads(task)
    if not isinstance(obj, dict) or set(obj) != {"scene", "actions"} or not isinstance(obj["scene"], str):
        raise ValueError("Expected scene and actions")
    return obj["scene"], preflight(obj["scene"], obj["actions"])


class SkillAPI:
    """在仿真主线程绑定场景动作。dispatch 接收一个 JSON 对象并返回可序列化的反馈。"""
    def __init__(self, scene, handlers):
        if scene not in SCENES or set(handlers) != set(SCENES[scene]):
            raise ValueError("Handler mismatch")
        self.scene = scene
        self.handlers = dict(handlers)
        self.history = []
        self.results = []
        self.failed = False

    def allowed(self):
        return () if self.failed else available(self.scene, self.history)

    def dispatch(self, action):
        call = check_action(self.scene, action)
        name = call.pop("skill")
        if name not in self.allowed():
            raise ValueError(f"{name} unavailable, expected {self.allowed()}")
        start = time.perf_counter()
        result = dict(skill=name, arguments=call)
        try:
            data = {} if name in TERMINAL else self.handlers[name](**call)
            result.update(status="stopped" if name == "stop" else "ok", data=data)
            json.dumps(result, allow_nan=False)
            self.history.append(name)
        except Exception as exc:
            self.failed = True
            result.pop("data", None)
            result.update(status="failed", reason=str(exc))
            raise
        finally:
            result["elapsed_s"] = round(time.perf_counter()-start, 3)
            result["allowed"] = list(self.allowed())
            self.results.append(result)
        return result
