"""Offline regressions against G1 USD order observed 2026-12-26 and Unitree channel maps."""
import os
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

from simulation.agent import read_task
from simulation.unitree_motion import BODY, URDF, align, dex3_target

NAMES = """
left_hip_pitch_joint
right_hip_pitch_joint
waist_yaw_joint
left_hip_roll_joint
right_hip_roll_joint
waist_roll_joint
left_hip_yaw_joint
right_hip_yaw_joint
waist_pitch_joint
left_knee_joint
right_knee_joint
left_shoulder_pitch_joint
right_shoulder_pitch_joint
left_ankle_pitch_joint
right_ankle_pitch_joint
left_shoulder_roll_joint
right_shoulder_roll_joint
left_ankle_roll_joint
right_ankle_roll_joint
left_shoulder_yaw_joint
right_shoulder_yaw_joint
left_elbow_joint
right_elbow_joint
left_wrist_roll_joint
right_wrist_roll_joint
left_wrist_pitch_joint
right_wrist_pitch_joint
left_wrist_yaw_joint
right_wrist_yaw_joint
left_hand_index_0_joint
left_hand_middle_0_joint
left_hand_thumb_0_joint
right_hand_index_0_joint
right_hand_middle_0_joint
right_hand_thumb_0_joint
left_hand_index_1_joint
left_hand_middle_1_joint
left_hand_thumb_1_joint
right_hand_index_1_joint
right_hand_middle_1_joint
right_hand_thumb_1_joint
left_hand_thumb_2_joint
right_hand_thumb_2_joint
""".split()


class UnitreeTests(unittest.TestCase):
    def test_channel_indices(self):
        ids = align(NAMES)
        self.assertEqual(ids["body"], [0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8, 11, 15, 19, 21, 23, 25, 27, 12, 16, 20, 22, 24, 26, 28])
        self.assertEqual(ids["left"], [31, 37, 41, 30, 36, 29, 35])
        self.assertEqual(ids["right"], [34, 40, 42, 33, 39, 32, 38])
        self.assertEqual(sorted(sum(ids.values(), [])), list(range(43)))

    def test_reordered_asset(self):
        ids = align(NAMES[::-1])
        self.assertEqual(ids["right"][0], 42 - 34)
        self.assertEqual(ids["body"][22], 42 - 12)

    def test_wrong_robot(self):
        for bad in (NAMES[:-1], NAMES[:-1] + [NAMES[0]], NAMES[:-1] + ["other"]):
            with self.assertRaises(ValueError):
                align(bad)

    def test_arm_chain(self):
        joints = ElementTree.parse(URDF).findall("joint")
        self.assertEqual([j.get("name") for j in joints], BODY[15:])

    def test_dex3(self):
        self.assertEqual(dex3_target("left", 0), [0]*7)
        right = [0, -0.5, -1.2, 1, 1.2, 1, 1.2]
        self.assertEqual(dex3_target("right", 1), right)
        self.assertEqual(dex3_target("left", 0.5), [-v/2 for v in right])
        for bad in (-1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                dex3_target("right", bad)
        with self.assertRaises(ValueError):
            dex3_target("other", 0)

    def test_local_entry(self):
        with patch.dict(os.environ, G1_TASK="4"):
            self.assertEqual(read_task(), ("4", None))
