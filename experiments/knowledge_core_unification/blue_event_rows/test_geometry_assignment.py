import unittest

from audit import validate_assignment_metadata
from geometry_assignment import rotation_context


class GeometryAssignmentTests(unittest.TestCase):
    def test_true_assignment_rotates_south(self):
        self.assertEqual(rotation_context("event_geometry", "true"), "south")

    def test_swapped_assignment_rotates_north(self):
        self.assertEqual(rotation_context("event_geometry", "swapped"), "north")

    def test_scope_only_never_rotates(self):
        self.assertIsNone(rotation_context("scope_only", "true"))
        self.assertIsNone(rotation_context("scope_only", "swapped"))

    def test_unknown_binding_refuses(self):
        with self.assertRaises(ValueError):
            rotation_context("other", "true")

    def test_unknown_assignment_refuses(self):
        with self.assertRaises(ValueError):
            rotation_context("event_geometry", "other")

    def test_legacy_baseline_geometry_receipt_remains_auditable(self):
        validate_assignment_metadata("event_geometry", {"binding": "event_geometry"}, "train", legacy_baseline=True)
        validate_assignment_metadata("scope_only", {"binding": "scope_only"}, "eval", legacy_baseline=True)

    def test_baseline_accepts_only_fixed_assignment_when_metadata_exists(self):
        validate_assignment_metadata("event_geometry", {"assignment": "true", "phase": "fixed"})
        with self.assertRaises(RuntimeError):
            validate_assignment_metadata("event_geometry", {"assignment": "swapped", "phase": "train"})

    def test_swap_arm_requires_training_swap(self):
        validate_assignment_metadata("assignment_swap", {"assignment": "swapped", "phase": "train"}, "train")
        with self.assertRaises(RuntimeError):
            validate_assignment_metadata("assignment_swap", {"assignment": "true", "phase": "train"}, "train")

    def test_swap_cannot_self_declare_phase(self):
        with self.assertRaises(RuntimeError):
            validate_assignment_metadata("assignment_swap", {"assignment": "true", "phase": "eval"})

    def test_missing_modern_baseline_metadata_refused(self):
        with self.assertRaises(RuntimeError):
            validate_assignment_metadata("scope_only", {"binding": "scope_only"}, "train")

    def test_swap_arm_requires_true_evaluation_mapping(self):
        validate_assignment_metadata("assignment_swap", {"assignment": "true", "phase": "eval"}, "eval")
        with self.assertRaises(RuntimeError):
            validate_assignment_metadata("assignment_swap", {"assignment": "swapped", "phase": "eval"}, "eval")


if __name__ == "__main__":
    unittest.main()
