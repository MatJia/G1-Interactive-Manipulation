"""11. 一次桌面任务。VLM 选择技能，Python 校验参数，技能负责控制机器人。"""
import json
import os
from getpass import getpass

TARGETS = ("yellow_ball", "red_cube", "blue_cylinder")


def read_task():
    """在 Isaac 窗口出现前读取指令，避免等待输入时阻塞渲染。"""
    task = os.environ.get("G1_TASK")
    if task is None:
        print("本地测试  0 只观察    1 黄球    2 红方块    3 蓝圆柱")
        print("Arc Studio VLM  直接输入中文指令，例如 请把右手伸向那个黄色的球")
        task = input("选择编号或输入指令（回车本地测试黄球）> ")
    task = task.strip() or "1"
    if task in ("0", "1", "2", "3"):
        return task, None

    from .vlm import ArcVLM
    key = os.environ.get("G1_VLM_KEY") or getpass("Arc Studio 当前会话 API Key（输入隐藏）> ")
    if not key.strip():
        raise SystemExit("没有提供会话密钥，取消本次任务。")
    return task, ArcVLM(key.strip())


def validate(call):
    """模型只能选白名单内的动作，不能传坐标、关节角或 Python 表达式。"""
    if not isinstance(call, dict):
        raise ValueError("expected a single JSON object")
    if call.get("skill") == "reach_object":
        if set(call) != {"skill", "target"} or call["target"] not in TARGETS:
            raise ValueError("invalid reach target or extra parameters")
    elif set(call) != {"skill"} or call["skill"] not in ("observe", "done", "stop"):
        raise ValueError("invalid action")
    return call


def run_task(task, planner, skills):
    """一次任务最多伸手一次。仅在实际到位后允许模型确认伸手完成。"""
    mode = "vlm" if planner else "local"
    report = dict(mode=mode, status="stopped", steps=[])
    steps = report["steps"]
    rgb, objects = skills.observe()
    steps.append({"skill": "observe"})
    feedback = "初次观察，尚未执行动作。"
    try:
        for _ in range(3):
            if planner:
                call = validate(planner(task, rgb, feedback))
            elif task == "0" or "reach" in report:
                call = {"skill": "done"}
            elif task in ("1", "2", "3"):
                call = {"skill": "reach_object", "target": TARGETS[int(task)-1]}
            else:
                raise ValueError("unknown local test")
            name = call["skill"]
            print(f"AGENT [{mode}] {call}", flush=True)
            steps.append(call)
            if name == "stop":
                report["reason"] = "planner stopped the task"
                break
            if name == "done":
                if "reach" in report:
                    report["status"] = "done"
                else:
                    report["status"] = "observed"  # 只观察，绝不记为伸手成功
                break
            if "reach" in report:
                raise ValueError("only done or stop is allowed after a reach")
            if name == "observe":
                if len(steps) > 2:
                    raise ValueError("observation retry limit reached")
                rgb, objects = skills.observe()
                feedback = "已重新观察。请选择伸手、结束观察或停止。"
                continue

            target = call["target"]
            result, rgb = skills.reach_object(target, objects)
            report["reach"] = result
            if result["status"] != "reached":
                report["reason"] = result.get("reason", result["status"])
                break
            feedback = f"右手已到达 {target} 悬停点，编码器验证通过。请看动作后画面，选择 done 或 stop。"
    except (ValueError, OSError, RuntimeError) as exc:
        report["reason"] = str(exc)
    print("AGENT result", report["status"], report.get("reason", ""), flush=True)
    return report
