"""Offline contract, sequencing, local VLM transport and map tests."""
import json
import os
import unittest
from unittest.mock import patch

from simulation.agent import read_task
from simulation.skill_api import PICK, RETURN, SCENES, SkillAPI, check_action, parse_task, preflight
from simulation.vlm import ArcVLM, SHELF_PROMPT


class APITest(unittest.TestCase):
    def session(self, scene, run):
        return SkillAPI(scene, {k: run for k in SCENES[scene]})

    def test_shelf_choices(self):
        for preset, path in (("6", PICK), ("8", PICK+RETURN)):
            scene, actions = parse_task(preset+" chat")
            api = self.session(scene, lambda: {})
            self.assertNotIn("done", api.allowed())
            for call in preflight(scene, actions):
                self.assertIn(call["skill"], api.allowed())
                json.dumps(api.dispatch(call), allow_nan=False)
                if call["skill"] == "lift":
                    self.assertEqual(set(api.allowed()), {"done", "place", "stop"})
            self.assertEqual(api.history, [*path, "done"])
            self.assertFalse(api.allowed())

    def test_no_skips_or_double_actuation(self):
        for actions in ([{"skill": "pinch"}], [{"skill": "done"}],
                        [{"skill": "forward_1"}], [{"skill": "stop"}, {"skill": "forward_1"}],
                        [{"skill": "forward_1"}, {"skill": "squat"}]):
            with self.assertRaises(ValueError):
                preflight("shelf", actions)

    def test_no_cross_scene_calls(self):
        for scene, action in [("desk", {"skill": "forward"}), ("walk", {"skill": "hand"}),
                              ("shelf", {"skill": "turn_left", "seconds": 2}),
                              ("desk", {"skill": "observe", "code": "x"}),
                              ("arms", {"skill": "hand", "side": "other", "closure": 1})]:
            with self.assertRaises(ValueError):
                check_action(scene, action)

    def test_limits(self):
        for bad in [float("nan"), float("inf"), True, None, [], "1", -1, 100]:
            for scene, action in [
                ("walk", {"skill": "forward", "seconds": bad}),
                ("arms", {"skill": "move_arms", "delta_m": [0, bad, 0]}),
                ("arms", {"skill": "hand", "closure": bad, "side": "both"}),
                ("navigation", {"skill": "navigate", "goal_m": [bad, 0]})]:
                with self.assertRaises(ValueError):
                    check_action(scene, action)
        self.assertEqual(check_action("walk", {"skill": "stop_walking"})["seconds"], 1.5)
        with self.assertRaises(ValueError):
            preflight("walk", [{"skill": "left"}]*9)

    def test_execution_failure_latches(self):
        def fail():
            raise RuntimeError("contact lost")
        api = self.session("shelf", fail)
        with self.assertRaisesRegex(RuntimeError, "contact"):
            api.dispatch({"skill": "forward_1"})
        self.assertFalse(api.allowed())
        self.assertFalse(api.history)
        self.assertEqual(api.results[0]["status"], "failed")
        with self.assertRaises(ValueError):
            api.dispatch({"skill": "forward_1"})

    def test_json_input(self):
        raw = json.dumps(dict(scene="desk", actions=[dict(skill="observe")]))
        for t in ("7", "8", "8 chat", raw):
            with patch.dict(os.environ, G1_TASK=t):
                self.assertEqual(read_task(), (t, None))
        self.assertEqual(parse_task(raw)[1][-1], {"skill": "done"})
        for bad in ("[]", "{}", '{"scene":"walk","actions":[]}'):
            with self.assertRaises(ValueError):
                parse_task(bad)

    def test_validate_whole_plan_first(self):
        from simulation.runtime import execute
        moves = []
        api = self.session("walk", lambda **kw: moves.append(kw))
        with self.assertRaises(ValueError):
            execute(api, [{"skill": "forward"}, {"skill": "pinch"}])
        self.assertFalse(moves)

    def test_local_vlm_adapter(self):
        try:
            import numpy as np
            import PIL.Image
        except ImportError:
            self.skipTest("Requires NumPy and Pillow")
        with patch.dict(os.environ, G1_VLM_MODEL="test-model", G1_VLM_PORT="18766"), \
                patch("simulation.vlm.http.client.HTTPConnection") as conn:
            response = conn.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps({"choices": [
                {"finish_reason": "stop", "message": {"content": '{"skill":"stop"}'}}]})
            result = ArcVLM("unit-test", shelf=True)("停止", np.zeros((5, 5, 3), np.uint8), "stop")
            self.assertEqual(result, {"skill": "stop"})
            conn.assert_called_once_with("127.0.0.1", 18766, timeout=55)
            body = json.loads(conn.return_value.request.call_args.args[2])
            self.assertEqual(body["model"], "test-model")
            self.assertEqual(body["messages"][0]["content"], SHELF_PROMPT)
            self.assertNotIn("unit-test", str(body))


class RouteTests(unittest.TestCase):
    def setUp(self):
        try:
            import numpy as np
            from simulation import navigation
        except ImportError as e:
            self.skipTest(str(e))
        self.np = np
        self.nav = navigation

    def test_margin_and_blocked(self):
        grid = self.np.zeros((17, 20), bool)
        grid[:, 10] = True
        for opening in (0, 3):
            grid[7:7+opening, 10] = False
            with self.assertRaisesRegex(ValueError, "No route"):
                self.nav.path_on_grid(grid, (3, 3), (3, 16), 2)
        grid[7:14, 10] = False
        path = self.nav.path_on_grid(grid, (3, 3), (3, 16), 2)
        self.assertGreater(len(path), 2)
        self.assertEqual(path[-1].tolist(), [3, 16])

    def test_detour(self):
        path = self.nav.route_to()
        self.assertGreater(len(path), 2)
        for a, b in zip(path, path[1:]):
            for p in self.np.linspace(a, b, 60):
                self.assertGreaterEqual(self.nav.clearance(p), self.nav.CLEARANCE)
        for target in [(1.2, 0.), (3., 0.)]:
            with self.assertRaises(ValueError):
                self.nav.route_to(target)


class ReportTests(unittest.TestCase):
    def test_export(self):
        import csv
        import tempfile
        from pathlib import Path
        from simulation import evaluate, runtime

        with tempfile.TemporaryDirectory() as d, patch.object(runtime, "ROOT", Path(d)):
            api = SkillAPI("navigation", {"navigate": lambda: {"goal_error_m": .06}})
            runtime.execute(api, [{"skill": "navigate"}])
            runtime.save_run(dict(scene="desk", status="running", results=[]))
            folder = Path(d) / "pickup" / "trial"
            folder.mkdir(parents=True)
            sample = dict(scene="shelf", mode="chat", status="stopped",
                          results=[dict(skill="release", elapsed_s=.3, status="failed")],
                          hold_2s_N=[[1., 2., 3., 0.], [3., .5, 2., 0.]])
            (folder / "result.json").write_text(json.dumps(sample), encoding="utf-8")
            evaluate.export(Path(d))
            with (Path(d) / "skill_runs.csv").open(encoding="utf-8-sig", newline="") as f:
                nav, shelf = csv.DictReader(f)
            self.assertEqual(nav["estimated_goal_error_m"], "0.06")
            self.assertEqual(shelf["min_finger_N"], "0.5")
            self.assertEqual(shelf["failed_skill"], "release")
            self.assertEqual(shelf["mode"], "chat")
