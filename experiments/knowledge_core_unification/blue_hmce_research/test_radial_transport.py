import unittest
from radial_transport import *
class TestRadial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=FactorWorld(5651,'path_hetero').build();cls.m=Radial(5651);cls.m.fit(*[[(r.source,r.base)for r in cls.rows if r.gold['split']==s]for s in ('fit','cal')]);cls.r=cls.rows[0];cls.chart=cls.m.charts(cls.r.source,cls.r.base)
    def test_gate_source_only(self):
        self.assertEqual(self.m.gate(),'pathheavy')
        x=self.m.allocate(self.r.source,self.r.base,'adaptive_qualified',self.chart)[0];y=self.m.allocate(self.r.source,self.r.base,'qualified_pathheavy',self.chart)[0];self.assertTrue(np.array_equal(x,y))
    def test_factor_math(self):
        t,r,a,sa=self.m.factors_tangent(self.r.source,self.r.base,self.chart);q=unit(self.r.base)
        self.assertLess(np.linalg.norm(t-r-a),1e-10);self.assertAlmostEqual(r@a,0,places=10);self.assertAlmostEqual(np.linalg.norm(r)**2+np.linalg.norm(a)**2,1,places=10);self.assertAlmostEqual(np.linalg.norm(a),np.linalg.norm(sa),places=10)
        for sl in SL.values():self.assertAlmostEqual(np.linalg.norm(t[sl]),np.linalg.norm((-r+sa)[sl]),places=10)
    def test_doses(self):
        for v in VARIANTS:
            o,t,ctl=self.m.allocate(self.r.source,self.r.base,v,self.chart);self.assertAlmostEqual(ctl['actual_angle'],0 if v=='stock'else ANGLE,places=6);self.assertAlmostEqual(ctl['radial_fraction']+ctl['angular_fraction'],1,places=9)
    def test_hybrid_independent(self):
        a=FactorWorld(5651,'path_hetero');b=FactorWorld(5651,'role_hetero');self.assertTrue(set(a.names).isdisjoint(b.names))
if __name__=='__main__':unittest.main()
