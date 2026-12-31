import unittest
import numpy as np
import torch
from .local_dendritic_intervention import Receiver
from .paired_credit import teach_pair,measure_pair

class PairedCreditTest(unittest.TestCase):
    def test_exact_common_mode_and_local_scope(self):
        torch.set_num_threads(1);r=Receiver(256,29101);teacher=Receiver(256,29101,teacher=True);rng=np.random.default_rng(42);c=rng.normal(size=64);z=rng.normal(size=256)
        a=teacher.episode(c,z,ticks=8);b=teacher.episode(c,-z,ticks=8);events=(a['spikes'][:,1,0],b['spikes'][:,1,0]);theta=r.theta()
        zero=np.zeros(256);control=teach_pair(r,c,(zero,zero),events,ticks=8,mode='contrast');self.assertFalse(control['weight_change']);self.assertEqual(theta,r.theta())
        assert teach_pair(r,c,(z,-z),events,ticks=8,mode='absolute')['physical_ticks']==16
        self.assertEqual(theta[:5],r.theta()[:5]);self.assertEqual(theta[8:],r.theta()[8:]);q=measure_pair(r,c,(z,-z),(a,b),8);self.assertGreaterEqual(q['contrast_spike_mse'],0)
        with self.assertRaises(ValueError):teach_pair(r,c,(z,-z),(events[0]+.5,events[1]),ticks=8)
