import unittest
import numpy as np
from test_wave35_historical_dendritic_credit import owner,context,step,sha
from native_slow_context import PassiveSlowContext
import torch

class SlowContext(unittest.TestCase):
    def test_external_gap_refusal_before_mutation(self):
        m=owner();p=PassiveSlowContext(m)
        out=p.step(torch.ones(8),organism_context=context(1),route_lock_ids=[0,1],learn=False,capture_mesh_eligibility=True)
        self.assertEqual(p.samples,1)
        self.assertAlmostEqual(float(p.read(0)[0]),1.,places=12)
        with self.assertRaises(ValueError):p.read(1)
        step(m,2);before=sha(m);old=p.state.copy()
        with self.assertRaises(ValueError):p.step(torch.ones(8),organism_context=context(3),route_lock_ids=[0,1],learn=False,capture_mesh_eligibility=True)
        self.assertEqual(sha(m),before);np.testing.assert_array_equal(p.state,old)
