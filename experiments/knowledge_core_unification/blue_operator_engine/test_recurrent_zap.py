import unittest
import numpy as np
from .recurrent_zap import *
class TestRecurrentZap(unittest.TestCase):
    def setUp(self):
        self.f=KnowledgeFrame(np.linspace(-.4,.4,64))
        self.map=np.array([[1.,0.],[1,0],[0,1],[0,1]])
        self.obs=PhysicalObservation('o',1,[.95,.6],[.01,.3],[1,4],[.0,.95],[.6,.1])
    def test_feedback_independent_and_sham(self):
        z=RecurrentZAP(self.map,[2,2,2,2],qualified=True,decay=.5,strength=2.)
        z.observe(self.obs)
        a=z.choose(self.f,[0,0,0,0],owner='o',tick=2,k=2,budget=4)
        b=z.choose(self.f,[0,0,0,0],owner='o',tick=2,k=2,budget=4,mode='sham')
        self.assertEqual(a.selected,(0,1));self.assertEqual(b.selected,(2,3))
        self.assertEqual(a.source_sha,self.f.identity);self.assertEqual(a.charged_work,b.charged_work)
        self.assertFalse(a.g.flags.writeable)
    def test_causal_refusal_and_static_fallback(self):
        z=RecurrentZAP(self.map,[1,2,1,2],qualified=False);z.observe(self.obs)
        a=z.choose(self.f,[0,2,1,3],owner='o',tick=2,budget=2,k=2)
        b=z.choose(self.f,[0,2,1,3],owner='o',tick=2,budget=2,k=2,mode='static')
        np.testing.assert_array_equal(a.g,b.g);self.assertFalse(a.qualified)
        for owner,t in [('o',1),('other',2)]:
            with self.assertRaises(ValueError):z.choose(self.f,[0,0,0,0],owner=owner,tick=t)
        with self.assertRaises(ValueError):z.observe(self.obs)
        with self.assertRaises(ValueError):z.choose(self.f,[0,0,0,0],owner='o',tick=2,budget=0)
    def test_immutable_source_and_observation(self):
        with self.assertRaises(ValueError):self.obs.atp.setflags(write=True)
        f=self.f.identity;z=RecurrentZAP(self.map,[1]*4,qualified=True);z.observe(self.obs)
        for _ in range(10):z.choose(self.f,[0]*4,owner='o',tick=2)
        self.assertEqual(f,self.f.identity)
if __name__=='__main__':unittest.main()
