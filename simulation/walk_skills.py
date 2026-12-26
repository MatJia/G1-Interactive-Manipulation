"""14. Unitree G1 速度策略的本地动作。速度以机器人自身为参考，限仿真平地。"""
from math import isfinite

# (前向 m/s，左向 m/s，逆时针 rad/s)
COMMANDS = {
    "forward": (0.48, 0., 0.), "backward": (-0.24, 0., 0.),
    "left": (0., 0.30, 0.), "right": (0., -0.30, 0.),
    "turn_left": (0.32, 0., 0.20), "turn_right": (0.32, 0., -0.20),
    "stop": (0., 0., 0.),
}
ALIASES = dict(zip("wsadqex", COMMANDS))
ALIASES.update(zip(("前进", "后退", "左移", "右移", "左转", "右转", "停步"), COMMANDS))


def walk_forward(seconds=2.0):
    return ("forward", seconds)


def walk_backward(seconds=2.0):
    return ("backward", seconds)


def move_sideways(side, seconds=2.0):
    if side not in ("left", "right"):
        raise ValueError("Choose left or right")
    return (side, seconds)


def turn(side, seconds=2.0):
    if side not in ("left", "right"):
        raise ValueError("Choose left or right")
    return ("turn_" + side, seconds)


def stop_walking(seconds=1.5):
    return ("stop", seconds)


def walk_plan(task):
    """5 演示全部方向。5 前进 左转 或 5 w q 可以自选。"""
    prefix, *tokens = task.lower().split()
    if prefix != "5" or len(tokens) > 8:
        raise ValueError("行走模式用 5 开头，最多 8 段")
    if not tokens:
        return [walk_forward(), walk_backward(), move_sideways("left"),
                move_sideways("right"), turn("left"), turn("right")]
    plan = []
    for token in tokens:
        name = ALIASES.get(token, token)
        if name not in COMMANDS:
            raise ValueError("使用 5 前进 后退 左移 右移 左转 右转 停步，动作间空格分隔")
        plan.append((name, 2.0))
    return plan


def schedule(plan):
    """返回每个阶段的末尾帧号。换方向前停步，最后维持平衡。"""
    stages = [("settle", "stop", 50)]
    for name, seconds in plan:
        if name not in COMMANDS or not isfinite(seconds) or not 0.5 <= seconds <= 6:
            raise ValueError("Invalid walking stage or duration")
        stages.append((name, name, stages[-1][2] + round(seconds * 50)))
        if name != "stop":
            stages.append(("brake", "stop", stages[-1][2] + 75))
    return stages


def velocity(command, frame, remaining):
    """起步 0.06 或 0.24 秒、收步 0.36 秒，保持浮点速度。"""
    start = 12 if command in ("forward", "backward") else 3
    ratio = min(1., (frame + 1) / start, remaining / 18)
    return tuple(v * ratio for v in COMMANDS[command])
