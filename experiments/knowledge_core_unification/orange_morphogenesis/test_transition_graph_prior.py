import unittest
from dataclasses import replace
from hashlib import sha256
import numpy as np
from .transition_graph_prior import HAPT_EDGES,transition_prior,permuted_prior
from .conditional_observer_geometry import ACTIONS,MeasuredDelta,ConditionalObserverGeometry
from .calibrated_observer_geometry import CalibratedObserverGeometry
def p(g,a,v,raw=None):
    s=f'{g}:{a}';return MeasuredDelta(s,g,a,raw or sha256(s.encode()).hexdigest(),(float(v),)*6)
class TestTransitionGraphPrior(unittest.TestCase):
    def setUp(self):
        self.fit=[p(f'f{i}',a,(i-2)*.4)for i in range(5)for a in ACTIONS];self.cal=[p(f'c{i}',a,(i-2)*.4)for i in range(5)for a in ACTIONS]
    def test_graph_correlation_and_control(self):
        R=transition_prior(HAPT_EDGES);wrong=permuted_prior(396)
        self.assertEqual(R[0,6],-.5);self.assertEqual(R[0,12],-.25);self.assertEqual(R[0,1],0.)
        np.testing.assert_array_equal(np.diag(R),np.ones(36))
        np.testing.assert_allclose(np.linalg.eigvalsh(R),np.linalg.eigvalsh(wrong))
        self.assertFalse(np.array_equal(R,wrong))
        with self.assertRaises(ValueError):transition_prior(HAPT_EDGES[:-1])
    def test_prior_pin_and_reverse_prediction(self):
        R=transition_prior(HAPT_EDGES);a=ConditionalObserverGeometry(self.fit,shrinkage=1.);b=ConditionalObserverGeometry(self.fit,shrinkage=1.,structural_prior=R)
        self.assertNotEqual(a.pin(),b.pin())
        s=b.start('held',(7,),(8,),expected_model=b.pin());before=b.predict(s,expected_session=s.pin());q=b.observe(s,p('held',7,1.),expected_session=s.pin(),requested_action=7);after=b.predict(q,expected_session=q.pin())
        self.assertTrue(np.all(after[...,0]>before[...,0]))
        x=np.eye(36);x[0,1]=x[1,0]=2.
        with self.assertRaises(ValueError):ConditionalObserverGeometry(self.fit,shrinkage=1.,structural_prior=x)
        with self.assertRaises(AttributeError):del b._sealed
    def test_cal_receipt_hardened(self):
        l=CalibratedObserverGeometry(self.fit,self.cal,(7,8,9),(10,11,12),structural_prior=transition_prior(HAPT_EDGES))
        s=l.start('held',expected_lease=l.pin());r=l.predict(s,expected_session=s.pin());self.assertTrue(l.verify(s,r,expected_session=s.pin()))
        self.assertFalse(l.verify(s,replace(r,execution_permitted=0),expected_session=s.pin()))
        self.assertFalse(l.verify(s,replace(r,probabilities=r.probabilities.astype(np.float32)),expected_session=s.pin()))
        with self.assertRaises(AttributeError):del l._sealed
