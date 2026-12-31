import unittest
import numpy as np
import torch
from .local_eligibility_sender import eligibility,LocalEligibilitySender
class TestEligibility(unittest.TestCase):
    def test_energy_and_state_gating(self):
        m=np.array([-.1,-.3,.1,-.1,-.1]);a=np.array([1,1,1,0,1]);d=np.array([0,0,0,0,1]);np.testing.assert_array_equal(eligibility(m,a,d),[4,1,1,1,1])
        s=LocalEligibilitySender(128,256,7);s.set(np.ones(256),1.);x=torch.ones(1,64)*.05;b=s.drive(x);s.gate=np.where(np.arange(128)%3==0,4.,1.);q=s.drive(x);torch.testing.assert_close(b.norm(),q.norm(),atol=1e-7,rtol=1e-6);self.assertTrue(torch.all(q>=0))
