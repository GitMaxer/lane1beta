import unittest
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_stage3.distributed import Theta,unit

class PhaseIntegrityTests(unittest.TestCase):
    def test_normalization_overflow_fails_closed(self):
        with self.assertRaises(ValueError):
            unit(np.array([1.7e308+1.7e308j]))
        np.testing.assert_allclose(abs(unit(np.array([3+4j]))),1.,atol=1e-7)
    def test_frozen_theta_copies_inventory(self):
        contexts=['A'];roles=['q']
        model=Theta(256,contexts,roles,np.eye(1),np.arange(128)[None,:])
        pin=model.pin
        contexts[0]='B';roles[0]='r'
        self.assertEqual(model.contexts,('A',));self.assertEqual(model.roles,('q',))
        self.assertEqual(model.pin,pin)
