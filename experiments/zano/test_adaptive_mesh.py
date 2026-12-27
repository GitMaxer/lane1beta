import unittest
import math
from adaptive_mesh import Mesh

class Tests(unittest.TestCase):
    def test_delay(self):
        m=Mesh(2,[(0,1,3,.8)])
        y=[m.tick([1.,0.]) for _ in range(5)]
        self.assertTrue(all(v[1]==0 for v in y[:3]))
        self.assertGreater(y[3][1],0)
    def test_stability(self):
        m=Mesh(3,[(0,1,3,.8),(1,2,5,.7),(2,0,2,-.4)])
        for t in range(10000):
            m.tick([float(t%100<20),0.,0.],[.2,.2,-.1])
            self.assertTrue(all(math.isfinite(v) and 0<=v<=1 for v in m.x+m.energy))
            self.assertTrue(all(-1<=v<=1 for v in m.w))
    def test_intervention(self):
        edges=[(0,1,3,.2),(1,0,2,.1)]
        a,b=Mesh(2,edges),Mesh(2,edges)
        for _ in range(500):
            a.tick([1.,0.],[0.,.5],1.)
            b.tick([1.,0.],[0.,.5],0.)
        self.assertEqual(b.w,[.2,.1])
        self.assertGreater(a.w[0],b.w[0])
        self.assertGreater(a.x[1],b.x[1])
