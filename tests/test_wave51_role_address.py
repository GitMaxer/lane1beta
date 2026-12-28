"""Pure prompt-address contract, without Torch or target data."""
import math
import unittest

from ziwago.cognition.language.role_address import (
    split_scene_request, bind_request, MAX_REQUEST_TOKENS)


class RoleAddressTest(unittest.TestCase):
    def test_explicit_boundary_only(self):
        self.assertEqual(split_scene_request("scene\nmore\n Who gave? "), ("scene\nmore", "Who gave?"))
        for prompt in ("Who gave?", "", "\nWho gave?", "scene\n"):
            self.assertIsNone(split_scene_request(prompt))

    def test_binding_changes_with_order_and_token(self):
        a = [1., -1., 1., -1., 1., 1., -1., 1.]
        b = [-1., -1., 1., 1., -1., 1., 1., 1.]
        c = [1., 1., -1., 1., -1., -1., 1., 1.]
        key = bind_request([a,b])
        self.assertAlmostEqual(sum(x*x for x in key), 1.)
        self.assertEqual(key, bind_request([a,b]))
        self.assertNotEqual(key, bind_request([b,a]))
        self.assertNotEqual(key, bind_request([a,c]))

    def test_invalid_input_rejected(self):
        for vectors in ([], [[0.,0.]], [[1.]], [[1.,math.nan]],
                        [[1.,2.],[1.]], [[1.,2.]]*(MAX_REQUEST_TOKENS+1)):
            with self.assertRaises(ValueError):
                bind_request(vectors)
