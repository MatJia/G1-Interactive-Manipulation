"""11. 一次桌面任务。VLM 选择技能，Python 校验参数，技能负责控制机器人。"""
import os
from getpass import getpass

from .skill_api import TARGETS, check_action


def read_task():
    """在 Isaac 窗口出现前读取指令，避免等待输入时阻塞渲染。"""
    task = os.environ.get("G1_TASK")
    if task is None:
        print("本地测试  0 只观察    1 黄球    2 红方块    3 蓝圆柱    4 Unitree 双臂抬起、握拳、张开、复位")
        print("行走测试  5 六向演示    也可输入 5 前进 左转 左移（空格分隔，每段自动停步）")
        print("桌下夹取  6 完整演示    6 chat 由当前对话逐步确认")
        print("新任务    7 已知地图绕障    8 夹起放回并起身    8 chat 逐步确认")
        print("统一 API  可粘贴 JSON 计划，详见 SKILLS.md")
        print("当前对话  输入 @ 加任务，例如 @把右手伸向画面最左边的物体")
        print("Arc Studio VLM  直接输入中文指令，例如 请把右手伸向那个黄色的球")
        task = input("选择编号或输入指令（回车本地测试黄球）> ")
    task = task.strip() or "1"
    if task.startswith(("{", "[")) or task in ("7", "8", "8 chat", "0", "1", "2", "3", "4", "6", "6 chat") or task.split()[0] == "5":
        return task, None

    if task.startswith("@"):
        from .chat_bridge import ChatPlanner
        instruction = task[1:].strip()
        if not instruction:
            raise SystemExit("@ 后面需要写明任务。")
        print("等待时请在当前对话里告诉助手读取 G1 画面。每轮限时 5 分钟。")
        return instruction, ChatPlanner()

    from .vlm import ArcVLM
    key = os.environ.get("G1_VLM_KEY") or getpass("Arc Studio 当前会话 API Key（输入隐藏）> ")
    if not key.strip():
        raise SystemExit("没有提供会话密钥，取消本次任务。")
    return task, ArcVLM(key.strip(), shelf=task.startswith("shelf "))


def validate(call):
    """模型只能选白名单内的动作，不能传坐标、关节角或 Python 表达式。"""
    return check_action("desk", call)


def run_task(task, planner, skills):
    """一次任务最多伸手一次。仅在实际到位后允许模型确认伸手完成。"""
    mode = getattr(planner, "mode", "vlm") if planner else "local"
    report = dict(mode=mode, status="stopped", steps=[])
    steps = report["steps"]
    from .runtime import desk_api
    api, images = desk_api(skills)
    report["results"] = api.results
    feedback = "初次观察，尚未执行动作。"
    try:
        api.dispatch({"skill": "observe"})
        steps.append({"skill": "observe"})
        for _ in range(3):
            rgb = images["rgb"]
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
            api.dispatch(call)
            if name == "stop":
                report["reason"] = "planner stopped the task"
                break
            if name == "done":
                if "reach" in report:
                    report["status"] = "done"
                else:
                    report["status"] = "observed"  # 只观察，绝不记为伸手成功
                break
            if name == "observe":
                feedback = "已重新观察。请选择伸手、结束观察或停止。"
                continue

            target = call["target"]
            report["reach"] = images["reach"]
            feedback = f"右手已到达 {target} 悬停点，编码器验证通过。请看动作后画面，选择 done 或 stop。"
    except (ValueError, OSError, RuntimeError) as exc:
        report["reason"] = str(exc)
        if "reach" in images:
            report["reach"] = images["reach"]
    print("AGENT result", report["status"], report.get("reason", ""), flush=True)
    return report
