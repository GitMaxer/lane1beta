import unittest
import numpy as np
import torch
from .local_dendritic_intervention import Receiver,interaction

class LocalDendriteTest(unittest.TestCase):
    def test_exact_gram_and_local_credit(self):
        torch.set_num_threads(1);rng=np.random.default_rng(42);c=rng.normal(size=64);z=rng.normal(size=256);p=rng.permutation(256);s=rng.choice((-1,1),256)
        a=np.stack([interaction(c,z),interaction(c,-z)]);b=np.stack([interaction(c,z[p]*s),interaction(c,-z[p]*s)]);np.testing.assert_allclose(a@a.T,b@b.T,atol=1e-14)
        t=Receiver(256,51,teacher=True);r=Receiver(256,51);v=t.episode(c,z,ticks=8);before=r.theta();out=r.episode(c,z,teacher_trace=v['spikes'][:,1,0,:],ticks=8,credit='event_trace')
        self.assertEqual(before[:5],r.theta()[:5]);self.assertEqual(before[8:],r.theta()[8:]);self.assertEqual(r.mesh.total_updates,0)
        frozen=r.theta();x=r.episode(c,z,ticks=8);y=r.episode(c,z,ticks=8);self.assertEqual(frozen,r.theta());np.testing.assert_array_equal(x['mesh'],y['mesh'])
        with self.assertRaises(ValueError):r.episode(c,z,teacher_trace=np.zeros((7,64)),ticks=8)
