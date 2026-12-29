import unittest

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


if __name__ == "__main__":
    unittest.main()
