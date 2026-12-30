import unittest
from dyad_binding import *

class TestDyad(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=World(5527,'stable_local').build();cls.m=Binding(5527)
        cls.m.fit(*[[(r.source,r.base)for r in cls.rows if r.gold['split']==s]for s in ('fit','cal')])
    def test_source_disjoint(self):
        fit={r.gold['pair_group']for r in self.rows if r.gold['split']=='fit'}
        held={r.gold['pair_group']for r in self.rows if r.gold['split']=='held_joint'}
        self.assertFalse(fit&held)
        self.assertTrue(set(self.m.fit_source_ids).isdisjoint(self.m.cal_source_ids))
    def test_measured_qualification(self):
        self.assertEqual(set(self.m.model),{'role/global','path/global'})
        self.assertEqual(self.m.snapshot()['actual_active_coefficients'],912)
    def test_order_and_role(self):
        g=defaultdict(list)
        for r in self.rows:
            if r.gold['split']=='held_joint':g[r.gold['role_pair']].append(r)
        a,b=next(iter(g.values()))
        def v(r,k):return self.m.encode(r.source,r.base,k,'typed64')[0]
        self.assertTrue(np.array_equal(v(a,'static_bag'),v(b,'static_bag')))
        self.assertTrue(np.array_equal(v(a,'signed_vsa')[:20],v(b,'signed_vsa')[:20]))
        self.assertFalse(np.array_equal(v(a,'signed_vsa'),v(b,'signed_vsa')))
    def test_paraphrase_and_unknown(self):
        g=defaultdict(list)
        for r in self.rows:
            if r.gold['split']=='held_joint':g[r.gold['paraphrase_pair']].append(r)
        a,b=next(iter(g.values()))
        for k in VARIANTS[1:]:
            self.assertTrue(np.array_equal(self.m.encode(a.source,a.base,k,'typed64')[0],self.m.encode(b.source,b.base,k,'typed64')[0]))
        r=next(r for r in self.rows if r.gold['split']=='held_unknown')
        self.assertFalse(self.m.encode(r.source,r.base,'learned_local','typed64')[2])
    def test_sham_and_transport(self):
        r=self.rows[0];f=self.m.encode(r.source,r.base,'fixed_binding','typed64')[0].astype(float);a=self.m.encode(r.source,r.base,'learned_local','typed64')[0].astype(float);b=self.m.encode(r.source,r.base,'matched_sham','typed64')[0].astype(float)
        self.assertAlmostEqual(f@a,f@b,places=6);self.assertAlmostEqual(np.linalg.norm(a),np.linalg.norm(b),places=6)
        o=self.m.encode(r.source,r.base,'matched_sham','physical64')[0].astype(float);self.assertAlmostEqual(math.acos(unit(o)@unit(r.base)),ANGLE,places=6)
    def test_frozen(self):
        pin=to_json(self.m.snapshot())
        for r in self.rows[-5:]:self.m.encode(r.source,r.base,'learned_local','physical64')
        self.assertEqual(pin,to_json(self.m.snapshot()))
if __name__=='__main__':unittest.main()
