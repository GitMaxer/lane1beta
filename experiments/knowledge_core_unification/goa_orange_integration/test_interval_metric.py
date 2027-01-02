import unittest
import numpy as np
from ..goa_orange_geometry.geometry import ProductChart,ContextMetric
from .interval_metric import IntervalOutcomeBatch,interval_residual,fit_interval
from .interval_effect_session import IntervalEffectSession
from .witnessed_metric import WitnessedMetricSession
from .test_witnessed_metric import effect_world,KW,CONTEXTS


class IntervalTests(unittest.TestCase):
    def test_exact_paired_loss_and_point_limit(self):
        np.testing.assert_array_equal(interval_residual([0.,1.,4.],[1.,0.,1.],[2.,2.,3.]),[-1.,0.,1.])
        rng=np.random.default_rng(42);x=rng.normal(size=(30,4));y=rng.normal(size=(30,4));c=np.ones((30,1));d=((x-y)**2)@np.array([.5,2.,1.,3.]);b=IntervalOutcomeBatch(x,y,c,d,d,tuple(f'e{i}'for i in range(30)),tuple(f'g{i}'for i in range(30)),'v')
        chart=ProductChart((1,1,1,1),(0.,0.,0.,0.));a=fit_interval(chart,b,ridge=.001);old=ContextMetric.fit(chart,b.midpoint_diagnostic(),ridge=.001)
        np.testing.assert_allclose(a.weights,old.weights,atol=2e-6,rtol=0)
        with self.assertRaises(ValueError):IntervalOutcomeBatch(x,y,c,d,d-.1,b.evidence_ids,b.source_groups,'v')

    def test_exact_hkb_mixed_intervals_and_stale_refusal(self):
        body,atlas,m,r,*_=effect_world(321,counts=(24,10,6,0,0),effect_law='diagonal',interval_regime='mixed');before=body.dumps()
        with self.assertRaisesRegex(ValueError,'exact'):WitnessedMetricSession.fit(body,atlas,m,r['fit'],r['cal'],**KW)
        s=IntervalEffectSession.fit(body,atlas,m,r['fit'],r['cal'],contexts=CONTEXTS,predicate='effect',axis='outcome2',unit='unit2',dims=(1,1,1,1));self.assertTrue(s.calibrated);self.assertEqual(before,body.dumps())
        q=r['held'][0];out=s.rank((q.left_anchor,),(q.right_anchor,),shares=[1.,0.]);self.assertEqual(out.results[0].status,'candidate_only');self.assertFalse(out.results[0].candidates[0].execution_permitted)
        body.revoke(s.fit_observations.receipts[0].pins[0]);self.assertEqual(s.rank((q.left_anchor,),(q.right_anchor,),shares=[1.,0.]).results[0].status,'stale_interval_evidence')

    def test_uninformative_wide_intervals_do_not_promote(self):
        body,atlas,m,r,*_=effect_world(323,counts=(12,5,3,0,0),effect_law='diagonal',interval_regime='broad')
        s=IntervalEffectSession.fit(body,atlas,m,r['fit'],r['cal'],contexts=CONTEXTS,predicate='effect',axis='outcome2',unit='unit2',dims=(1,1,1,1));self.assertFalse(s.calibrated);q=r['held'][0]
        self.assertEqual(s.rank((q.left_anchor,),(q.right_anchor,),shares=[1.,0.]).results[0].status,'interval_no_qualified_gain')

if __name__=='__main__':unittest.main()
