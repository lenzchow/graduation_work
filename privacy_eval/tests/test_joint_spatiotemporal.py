import importlib.util
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "evaluate_joint_spatiotemporal.py"
SPEC = importlib.util.spec_from_file_location("joint", MODULE_PATH)
joint = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(joint)


class JointSimilarityTests(unittest.TestCase):
    def test_requires_both_spatial_and_temporal_thresholds(self):
        route = ("a", "b", "c")
        self.assertTrue(joint.is_joint_match(route, route, (1.0,), (1.0,), 0.8, 5.0))
        self.assertFalse(joint.is_joint_match(route, ("a", "c", "b"), (1.0,), (1.0,), 0.8, 5.0))
        self.assertFalse(joint.is_joint_match(route, route, (1.0,), (10.0,), 0.8, 5.0))

    def test_mismatched_lengths_are_not_joint_matches(self):
        self.assertFalse(joint.is_joint_match(("a", "b"), ("a", "b", "c"), (1.0,), (1.0, 1.0), 0.8, 5.0))


if __name__ == "__main__":
    unittest.main()
