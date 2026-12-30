import unittest
from common_frame import *

class TestFrame(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=World(5573,'context_local').build();cls.m=CommonFrame(5573)
        cls.m.fit(*[[(r.source,r.base)for r in cls.rows if r.gold['split']==s]for s in ('fit','cal')])
    def test_map_budget(self):
        for k,m in self.m.align.items():
            self.assertLessEqual(np.linalg.norm(m,2),CAP+1e-10)
            if k.startswith('orth'):self.assertLess(np.max(np.abs(m.T@m-np.eye(m.shape[0]))),1e-10)
    def test_source_disjoint_calibration(self):
        for q in self.m.align_qual:
            if q['qualified']:
                self.assertTrue(set(q['fit_sources']).isdisjoint(q['cal_sources']))
                self.assertLessEqual(q['cal_error'],MAX_CAL_ERROR)
                self.assertGreaterEqual(q['baseline_error']-q['cal_error'],LOCAL_MIN_GAIN)
    def test_sham_norm_angle(self):
        r=self.rows[0];vec=lambda v:self.m.encode(r.source,r.base,v,'typed64')[0].astype(float)
        a,b,c=map(vec,('learned_local','aligned_ridge','alignment_sham'));self.assertAlmostEqual(a@b,a@c,places=6);self.assertAlmostEqual(np.linalg.norm(b),np.linalg.norm(c),places=6)
    def test_unknown_frozen(self):
        pin=to_json(self.m.snapshot());r=next(r for r in self.rows if r.gold['split']=='held_unknown')
        self.assertFalse(self.m.encode(r.source,r.base,'aligned_ridge','physical64')[2]);self.assertEqual(to_json(self.m.snapshot()),pin)
    def test_random_reject(self):
        rows=World(5573,'random_view').build();m=CommonFrame(5573)
        m.fit(*[[(r.source,r.base)for r in rows if r.gold['split']==s]for s in ('fit','cal')]);self.assertEqual(len(m.model),0);self.assertEqual(len(m.align),0)
    def test_paraphrase(self):
        pairs=defaultdict(list)
        for r in self.rows:
            if r.gold['split']=='held_joint':pairs[r.gold['paraphrase_pair']].append(r)
        a,b=next(iter(pairs.values()))
        for v in ('aligned_orth','aligned_ridge','alignment_sham'):
            self.assertTrue(np.array_equal(self.m.encode(a.source,a.base,v,'typed64')[0],self.m.encode(b.source,b.base,v,'typed64')[0]))
if __name__=='__main__':unittest.main()
