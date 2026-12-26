"""本地文件往返测试，标准库即可运行。"""
import json
import os
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from simulation.agent import read_task
from simulation.chat_bridge import ChatPlanner, publish, reply_to


class FakeImage:
    def save(self, path):
        path.write_bytes(b"test frame")


class ChatTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_mode(self):
        with patch.dict(os.environ, G1_TASK="@ 伸向最左边的物体"):
            task, planner = read_task()
        self.assertEqual(task, "伸向最左边的物体")
        self.assertEqual(planner.mode, "chat")

    def start(self):
        planner = ChatPlanner(self.root, timeout=3)
        pool = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(pool.shutdown)
        self.addCleanup(planner.cancelled.set)
        future = pool.submit(planner.exchange, "伸手", FakeImage(), "观察")
        for _ in range(100):
            path = next(self.root.glob("*/request.json"), None)
            if path:
                return path.parent, future, planner
            time.sleep(0.01)
        self.fail("no frame")

    def test_round_trip(self):
        folder, future, _ = self.start()
        self.assertTrue((folder / "frame.png").exists())
        self.assertEqual(json.loads((folder / "request.json").read_text(encoding="utf-8"))["task"], "伸手")
        with self.assertRaises(ValueError):
            reply_to(folder.name, {"skill": "reach_object", "target": "red_cube", "angle": 4}, self.root)
        action = {"skill": "reach_object", "target": "blue_cylinder"}
        reply_to(folder.name, action, self.root)
        self.assertEqual(future.result(timeout=2), action)
        self.assertFalse((folder / "request.json").exists())
        with self.assertRaises(OSError):
            reply_to(folder.name, action, self.root)

    def test_wrong_frame(self):
        folder, future, _ = self.start()
        publish(folder / "reply.json", {"id": "old", "action": {"skill": "done"}})
        with self.assertRaises(ValueError):
            future.result(timeout=2)

    def test_cancel(self):
        folder, future, planner = self.start()
        planner.cancelled.set()
        with self.assertRaises(RuntimeError):
            future.result(timeout=2)
        self.assertFalse((folder / "request.json").exists())

    def test_timeout(self):
        with self.assertRaises(TimeoutError):
            ChatPlanner(self.root, timeout=0.01).exchange("test", FakeImage(), "")
        self.assertFalse(list(self.root.glob("*/request.json")))
