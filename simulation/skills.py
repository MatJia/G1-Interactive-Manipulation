"""G1 技能库。所有 Isaac 操作都在仿真主线程执行。"""
import json
from concurrent.futures import ThreadPoolExecutor
from time import monotonic, sleep

from PIL import Image
import isaacsim.core.experimental.utils.app as timeline
from isaacsim.core.simulation_manager import SimulationManager

from .vision import OUTPUT, capture_frame, save_frame
from .detection import run_detection
from .visual_reach import visual_reach


class DeskSkills:
    def __init__(self, robot, sensor, app):
        self.robot, self.sensor, self.app = robot, sensor, app

    def observe(self):
        rgb, depth = capture_frame(self.sensor, self.app)
        waist = [self.robot.get_joint_pos(f"waist_{axis}_joint")
                 for axis in ("yaw", "roll", "pitch")]
        save_frame(rgb, depth)
        objects, table = run_detection(rgb, depth, OUTPUT, waist, return_pose=True)
        self.table_rms_px = None if table is None else table[2]
        return rgb, objects

    def reach_object(self, target, objects):
        dt = SimulationManager.get_physics_dt()
        result = visual_reach(self.robot, objects, self.app, dt, target)
        result["target"] = target
        after, _ = capture_frame(self.sensor, self.app)
        Image.fromarray(after).save(OUTPUT / "after_reach.png")
        (OUTPUT / "reach.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result, after

    def responsive(self, planner):
        """等待推理时暂停物理时间并保持窗口响应。超时、关闭窗口均禁止后续动作。"""
        def decide(task, rgb, feedback):
            timeline.pause()
            pool = ThreadPoolExecutor(max_workers=1)
            future = pool.submit(planner, task, rgb, feedback)
            try:
                deadline = monotonic() + getattr(planner, 'timeout', 60)
                while not future.done():
                    if not self.app.is_running() or monotonic() > deadline:
                        raise RuntimeError("VLM cancelled or timed out")
                    self.app.update()
                    if decide.mode == "chat":
                        sleep(0.04)  # 等待人工回合时减少无效渲染
                if not self.app.is_running():
                    raise RuntimeError("window closed")
                return future.result()
            finally:
                if not future.done() and hasattr(planner, "cancelled"):
                    planner.cancelled.set()
                pool.shutdown(wait=False, cancel_futures=True)
                if self.app.is_running():
                    timeline.play()
        decide.mode = getattr(planner, "mode", "vlm")
        return decide
