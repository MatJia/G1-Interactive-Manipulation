import os
import unittest
from unittest.mock import patch

from simulation.agent import read_task

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None


class PickupTests(unittest.TestCase):
    def test_local_and_chat_modes_need_no_key(self):
        for value in ("6", "6 chat"):
            with patch.dict(os.environ, {"G1_TASK": value}, clear=True):
                self.assertEqual(read_task(), (value, None))


@unittest.skipIf(cv2 is None, "Requires the Isaac Sim OpenCV bundle")
class PickupVisionTests(unittest.TestCase):
    def setUp(self):
        from simulation.pick_vision import locate
        self.rgb = np.zeros((480, 848, 3), np.uint8)
        self.rgb[210:270, 394:454, 0] = 255
        self.depth = np.full((480, 848), .6)
        self.pose = (np.zeros(29), np.eye(3), np.zeros(3), .078)
        self.find = lambda **kw: locate(self.rgb, self.depth, *self.pose, **kw)
        # Synthetic camera looking vertically down from 1.12 m.
        camera = patch("simulation.pick_vision.camera_to_pelvis",
                       return_value=(np.diag([1., -1., -1.]), np.array([.38, -.22, 1.12])))
        camera.start()
        self.addCleanup(camera.stop)

    def test_center(self):
        np.testing.assert_allclose(self.find(), [.38, -.22, .481], atol=.001)

    def test_ambiguous(self):
        self.rgb[100:150, 100:150, 0] = 255
        with self.assertRaisesRegex(ValueError, "one visible"):
            self.find()

    def test_missing_depth(self):
        self.depth.fill(np.nan)
        with self.assertRaisesRegex(ValueError, "depth"):
            self.find()

    def test_inconsistent_second_view(self):
        with self.assertRaisesRegex(ValueError, "tracking"):
            self.find(previous=np.array([.45, -.22, .481]))
