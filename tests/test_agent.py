"""脱离 Isaac 和服务器，验证技能调度、错误处理和反馈。"""
import unittest

from simulation.agent import run_task


class FakeSkills:
    def __init__(self):
        self.moves = []
        self.count = 0

    def observe(self):
        self.count += 1
        return "before", ["yellow_ball"]

    def reach_object(self, target, objects):
        if target not in objects:
            return {"status": "skipped"}, "before"
        self.moves.append(target)
        return {"status": "reached"}, "after"


class TestAgent(unittest.TestCase):
    def setUp(self):
        self.skills = FakeSkills()
        self.reach = {"skill": "reach_object", "target": "yellow_ball"}

    def play(self, *calls):
        actions = iter(calls)
        return run_task("请把右手伸向那个黄色的球", lambda *_: next(actions), self.skills)

    def test_feedback(self):
        def plan(task, rgb, feedback):
            if rgb == "before":
                return self.reach
            self.assertEqual(rgb, "after")
            self.assertIn("yellow_ball", feedback)
            return {"skill": "done"}
        self.assertEqual(run_task("伸向黄球", plan, self.skills)["status"], "done")
        self.assertEqual(self.skills.moves, ["yellow_ball"])

    def test_observe_again(self):
        result = self.play({"skill": "observe"}, self.reach, {"skill": "done"})
        self.assertEqual(self.skills.count, 2)
        self.assertEqual(result["status"], "done")

    def test_no_motion(self):
        for call in [None, {}, {"skill": "grasp"}, dict(self.reach, angle=0),
                     dict(self.reach, target="red_cube"), {"skill": "stop"},
                     dict(self.reach, target="unknown"), {"skill": "done"}]:
            with self.subTest(call=call):
                self.assertNotEqual(self.play(call)["status"], "done")
                self.assertFalse(self.skills.moves)

    def test_repeated_reach(self):
        self.assertEqual(self.play(self.reach, self.reach)["status"], "stopped")
        self.assertEqual(len(self.skills.moves), 1)

    def test_timeout(self):
        def timeout(*_):
            raise TimeoutError("offline")
        self.assertEqual(run_task("伸向黄球", timeout, self.skills)["status"], "stopped")
        self.assertFalse(self.skills.moves)


if __name__ == "__main__":
    unittest.main()
