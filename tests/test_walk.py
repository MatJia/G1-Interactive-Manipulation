import os
import unittest
from unittest.mock import patch

from simulation.agent import read_task, validate
from simulation.walk_skills import (move_sideways, schedule, stop_walking, turn,
                                    velocity, walk_forward, walk_plan)


class WalkTests(unittest.TestCase):
    def test_local_entry(self):
        with patch.dict(os.environ, G1_TASK="5 前进 左转"):
            self.assertEqual(read_task(), ("5 前进 左转", None))
        self.assertEqual(walk_plan("5 前进 左转"), [walk_forward(), turn("left")])
        self.assertEqual(walk_plan("5 D x"), [move_sideways("right"), stop_walking(2)])

    def test_six_directions(self):
        stages = schedule(walk_plan("5"))
        self.assertEqual([p[0] for p in stages[1::2]],
                         ["forward", "backward", "left", "right", "turn_left", "turn_right"])
        self.assertTrue(all(p[1] == "stop" for p in stages[::2]))
        self.assertEqual(stages[-1][2], 1100)

    def test_directions_and_ramp(self):
        for name, axis, sign in (("forward", 0, 1), ("backward", 0, -1), ("left", 1, 1),
                                 ("right", 1, -1), ("turn_left", 2, 1), ("turn_right", 2, -1)):
            full = velocity(name, 25, 75)[axis] * sign
            self.assertGreater(full, 0)
            self.assertLess(velocity(name, 0, 100)[axis] * sign, full)
            self.assertLess(velocity(name, 99, 1)[axis] * sign, full)
        self.assertEqual(velocity("stop", 10, 20), (0., 0., 0.))

    def test_reject_bad_inputs(self):
        for task in ("5 跳跃", "5 " + "w " * 9, "9"):
            with self.assertRaises(ValueError):
                walk_plan(task)
        for t in (-1., float("nan"), 30.):
            with self.assertRaises(ValueError):
                schedule([walk_forward(t)])
        with self.assertRaises(ValueError):
            validate({"skill": "walk_forward"})

    def test_velocity_weights(self):
        import hashlib
        from pathlib import Path
        root = Path(__file__).resolve().parents[1] / "third_party/unitree_rl_lab"
        self.assertEqual(hashlib.sha256((root / "policy.onnx").read_bytes()).hexdigest(),
                         "610c27e463a8f666aa50a06346678c00b4df3859f10b54bcc1f817c28251406f")

    def test_balance_after_each_motion(self):
        self.assertEqual(schedule([walk_forward(1)]),
                         [("settle", "stop", 50), ("forward", "forward", 100), ("brake", "stop", 175)])
