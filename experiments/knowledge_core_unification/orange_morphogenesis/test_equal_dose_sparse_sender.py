import unittest
import numpy as np
import torch
from .equal_dose_sparse_sender import EqualDoseSparseSender
class TestEqualDose(unittest.TestCase):
    def test_equal_source_norm(self):
        s=EqualDoseSparseSender(128,1024,369);x=torch.ones(1,64)*.05;r=np.random.default_rng(42);v=[]
        for _ in range(3):s.set(r.normal(size=1024),1.5);v.append(s.drive(x).norm())
        torch.testing.assert_close(v[0],v[1]);torch.testing.assert_close(v[1],v[2]);s.set(np.zeros(1024),1.5);self.assertEqual(float(s.drive(x).sum()),0.)
