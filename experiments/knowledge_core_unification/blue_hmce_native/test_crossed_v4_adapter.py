import dataclasses,unittest
from unittest.mock import patch
import numpy as np
import crossed_panel as v4
import crossed_v4_adapter as v
class V4Adapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.rows,cls.cert=v.compact('A');cls.atlas,cls.fit=v.make_atlas('A',3461,cls.rows)
    def test_exact_certified_foldover(self):
        self.assertEqual(len(self.rows),120)
        for split,r in self.cert['splits'].items():
            self.assertEqual(r['rows'],40);self.assertEqual(r['groups'],2)
            self.assertTrue(all(b==20 for b in r['bit_high_counts'].values()));self.assertTrue(all(x['disjoint_pairs']>=4 and x['independent_groups']==2 for x in r['pair_coverage'].values()))
    def test_fit_cal_no_held_no_teacher_dependency(self):
        with patch.object(v4,'required_response',side_effect=AssertionError('teacher route')):
            a,r=v.make_atlas('A',3461,self.rows)
            self.assertEqual(r['summary']['fit_rows'],80);self.assertEqual(r['summary']['cal_rows'],80)
            self.assertTrue(all(x['split']in('fit','cal')for x in r['source_receipts']))
            for z in(self.rows[0],self.rows[-1]):
                d,g=v.direction(a,z,'adaptive');self.assertEqual(d.shape,(64,));self.assertAlmostEqual(float(np.linalg.norm(d)),1.)
    def test_exact_source_id_invariance(self):
        x=self.rows[0];y=dataclasses.replace(x,source_id='independent-irrelevant-label')
        u,_=v.direction(self.atlas,x,'adaptive');z,_=v.direction(self.atlas,y,'adaptive');self.assertTrue(np.array_equal(u,z))
    def test_identity_ref_anchor_stability_under_alias(self):
        # Both rows are exact V4 source witnesses; alias changes name but
        # does not replace the explicit ref anchor in the first block.
        bb=tuple(0 for _ in range(7));b2=bb[:-1]+(1,)
        x,y=v4.source(0,bb),v4.source(0,b2)
        a,b=v4.observations(x)[0],v4.observations(y)[0]
        u=self.atlas.encode(a,variant='adaptive').typed;z=self.atlas.encode(b,variant='adaptive').typed
        self.assertTrue(np.array_equal(u[:20],z[:20]));self.assertFalse(np.array_equal(u[20:],z[20:]))
if __name__=='__main__':unittest.main(verbosity=2)
