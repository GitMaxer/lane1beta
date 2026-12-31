import unittest
import numpy as np
from .latent_physical_domains import discover,nearest,ari
class TestDomains(unittest.TestCase):
    def test_unlabelled_stable_domains(self):
        rng=np.random.default_rng(5501);c=np.array([[0,0],[4,0],[0,4.]])
        x=np.concatenate([q+rng.normal(0,.1,(16,2)) for q in c]);y=np.concatenate([q+rng.normal(0,.1,(8,2)) for q in c]);(score,name,k,cent,mean,scale,sil,st),_=discover({'x':x},{'x':y},100)
        self.assertEqual(k,3);self.assertAlmostEqual(ari(nearest((y-mean)/scale,cent),np.repeat(range(3),8)),1.)
