"""Dependency-free checks for the dashboard navigation and CV module surface."""
import ast
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_DASHBOARDS = [
    "Home", "Video analysis", "Tactical pitch", "Offside analysis",
    "Player analytics", "Team analytics", "Ball analytics",
    "Camera & performance", "Classical view", "Evaluation", "Export",
]


class DashboardContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app_tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
        cls.vision_tree = ast.parse((ROOT / "vision.py").read_text(encoding="utf-8"))

    def test_all_eleven_dashboard_routes_are_present(self):
        labels = None
        routes = set()
        for node in ast.walk(self.app_tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "radio":
                if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "Dashboard":
                    labels = [item.value for item in node.args[1].elts]
            if isinstance(node, ast.Compare) and isinstance(node.left, ast.Name) and node.left.id == "dashboard":
                routes.update(item.value for item in node.comparators if isinstance(item, ast.Constant) and isinstance(item.value, str))
        self.assertEqual(labels, EXPECTED_DASHBOARDS)
        self.assertTrue(set(EXPECTED_DASHBOARDS).issubset(routes))

    def test_core_cv_functions_exist(self):
        functions = {node.name for node in self.vision_tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        self.assertTrue({
            "Detector", "team_colors", "homography", "project_players",
            "offside_decision", "draw_analysis", "draw_pitch", "read_jersey_number",
        }.issubset(functions))

    def test_offside_geometry_directions_band_and_manual_override(self):
        # The offside decision function is pure geometry; stub imaging packages
        # so this logic test can run even before optional CV dependencies install.
        fake_numpy = types.ModuleType("numpy")
        fake_numpy.ndarray = object
        fake_numpy.float32 = lambda value: value
        fake_numpy.clip = lambda value, low, high: max(low, min(high, value))
        spec = importlib.util.spec_from_file_location("pitchvision_test_vision", ROOT / "vision.py")
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"numpy": fake_numpy, "cv2": types.ModuleType("cv2"), spec.name: module}):
            spec.loader.exec_module(module)

            def player(x, team, player_id):
                return module.Detection((player_id, 0, player_id + 4, 10), .9, "player", team, (x, 30.0), player_id)

            right_attack = [player(92, 0, 1), player(80, 0, 2), player(90, 1, 3), player(95, 1, 4)]
            self.assertEqual(module.offside_decision(right_attack, 0, 1, 88)["status"], "candidate")
            close_call = [player(90.5, 0, 1), player(80, 0, 2), player(90, 1, 3), player(95, 1, 4)]
            self.assertEqual(module.offside_decision(close_call, 0, 1, 88)["status"], "close")
            left_attack = [player(13, 0, 1), player(22, 0, 2), player(10, 1, 3), player(15, 1, 4)]
            self.assertEqual(module.offside_decision(left_attack, 0, -1, 20)["status"], "candidate")
            manual_line = [player(90, 0, 1), player(80, 0, 2), player(95, 1, 4)]
            self.assertEqual(module.offside_decision(manual_line, 0, 1, None, 88)["status"], "candidate")
            normalized = module.Detection((0, 0, 20, 80), .9, "player", 0, None, 5)
            module.project_players([normalized], None, (100, 200))
            self.assertAlmostEqual(normalized.pitch_xy[0], 5.25)
            self.assertAlmostEqual(normalized.pitch_xy[1], 54.4)
            no_calibration = [player(49, 0, 1), player(35, 0, 2), player(47, 1, 3), player(48, 1, 4)]
            self.assertEqual(module.offside_decision(no_calibration, 0, 1, require_halfway=False)["status"], "candidate")


if __name__ == "__main__":
    unittest.main()

