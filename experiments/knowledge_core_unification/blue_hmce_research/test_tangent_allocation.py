import unittest
from tangent_allocation import *
class TestTangent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=World(5623,'context_local').build();cls.m=Allocation(5623);cls.m.fit(*[[(r.source,r.base)for r in cls.rows if r.gold['split']==s]for s in ('fit','cal')]);cls.r=cls.rows[0];cls.chart=cls.m.charts(cls.r.source,cls.r.base)
    def test_exact_dose(self):
        for v in VARIANTS:
            o,t,r=self.m.allocate(self.r.source,self.r.base,v,self.chart);self.assertAlmostEqual(r['actual_angle'],0 if v=='stock'else ANGLE,places=6);self.assertAlmostEqual(r['norm'],1,places=6);self.assertAlmostEqual(r['dot_q_t'],0,places=9)
    def test_exact_energies(self):
        for v,f in [('role_shared',0),('path_shared',1),('mix_shared25',.25),('mix_shared50',.5),('mix_shared75',.75),('mix_sham50',.5)]:
            o,t,r=self.m.allocate(self.r.source,self.r.base,v,self.chart);e=r['realized_tangent_energy'];self.assertAlmostEqual(e['path'],f,places=9);self.assertAlmostEqual(e['role'],1-f,places=9);self.assertEqual(e['identity'],0);self.assertEqual(e['context'],0)
    def test_same_channel_sham(self):
        _,a,r=self.m.allocate(self.r.source,self.r.base,'path_shared',self.chart);_,b,s=self.m.allocate(self.r.source,self.r.base,'path_sham',self.chart);self.assertFalse(np.array_equal(a,b));self.assertAlmostEqual(r['realized_tangent_energy']['path'],s['realized_tangent_energy']['path'],places=9);self.assertAlmostEqual(r['actual_angle'],s['actual_angle'],places=6)
    def test_frozen(self):
        pin=to_json(self.m.snapshot());x=self.rows[-1];self.m.allocate(x.source,x.base,'mix_local50',self.m.charts(x.source,x.base));self.assertEqual(to_json(self.m.snapshot()),pin)
if __name__=='__main__':unittest.main()
