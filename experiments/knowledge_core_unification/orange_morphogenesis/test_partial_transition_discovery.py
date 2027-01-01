import unittest
from .test_ranked_transition_discovery import data
from .partial_transition_discovery import PartialTransitionDiscovery,restricted_projectors
from .ranked_transition_discovery import PROJECTORS
import numpy as np
class TestPartialDiscovery(unittest.TestCase):
    def test_missing_entire_action(self):
        for j in (13,68):
            f=[p for p in data(23,j,'f')if p.action!=7];c=[p for p in data(24,j,'c')if p.action!=7];o=PartialTransitionDiscovery(f,c,7,seed=403,repetitions=127);r=o.read(expected_lease=o.pin())
            self.assertIsNotNone(r);self.assertEqual(r.projector,tuple(PROJECTORS[j].ravel()));self.assertTrue(o.verify(r,expected_lease=o.pin()))
            self.assertEqual(len(r.query),2 if r.rank==2 else 0);self.assertFalse(7 in r.query)
            o.withdraw(c[0].source,expected_lease=o.pin(),expected_source=c[0].pin());self.assertFalse(o.verify(r,expected_lease=o.pin()))
    def test_target_leak_and_projector(self):
        f=data(23,13,'f');c=[p for p in data(24,13,'c')if p.action!=7]
        with self.assertRaises(ValueError):PartialTransitionDiscovery(f,c,7,seed=403,repetitions=63)
        P=restricted_projectors(7);np.testing.assert_allclose(P@P,P,atol=1e-14)
