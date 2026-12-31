import unittest
from hashlib import sha256
import numpy as np
from .conditional_observer_geometry import ACTIONS,MeasuredDelta,ConditionalObserverGeometry

def p(g,a,v,source=None,raw=None):
    s=source or f'{g}:{a}'
    return MeasuredDelta(s,g,a,raw or sha256(s.encode()).hexdigest(),(float(v),)*6)
class TestConditionalObserverGeometry(unittest.TestCase):
    def setUp(self):
        self.f=[p(f'g{i}',a,0. if a==8 else float(i-2))for i in range(5)for a in ACTIONS]
        self.m=ConditionalObserverGeometry(self.f,shrinkage=.25);self.s=self.m.start('held',(7,8),(9,10),expected_model=self.m.pin())
    def test_informative_conditional(self):
        m,s=self.m,self.s;q=s.pin();v=m.scores(s,expected_session=q);self.assertGreater(v[7],.1);self.assertAlmostEqual(v[8],0.);self.assertEqual(m.choose(s,expected_session=q),7)
        before=m.predict(s,expected_session=q);n=m.observe(s,p('held',7,2.),expected_session=q,requested_action=7);after=m.predict(n,expected_session=n.pin())
        self.assertTrue(np.all(after[...,2]>before[...,2]));self.assertTrue(np.allclose(after.sum(-1),1.))
        self.assertTrue(np.all(after>=0));np.testing.assert_array_equal(m.predict(s,expected_session=q),before)
        with self.assertRaises(ValueError):m.predict(n,expected_session=q)
    def test_diagonal_prior_preserved(self):
        m=ConditionalObserverGeometry(self.f,shrinkage=1.);s=m.start('held',(7,8),(9,10),expected_model=m.pin());prior=m.predict(s,expected_session=s.pin());np.testing.assert_array_equal(prior,self.m.predict(self.s,expected_session=self.s.pin()))
        q=m.observe(s,p('held',7,2.),expected_session=s.pin(),requested_action=7);np.testing.assert_array_equal(prior,m.predict(q,expected_session=q.pin()))
    def test_qualification(self):
        m,s=self.m,self.s
        for x,a in ((p('other',7,1),7),(p('held',9,1),9),(p('held',7,1),8),(p('held',7,1,raw=self.f[0].content),7)):
            with self.assertRaises(ValueError):m.observe(s,x,expected_session=s.pin(),requested_action=a)
        with self.assertRaises(AttributeError):m.shrinkage=.9
        p0=self.f[0];m.withdraw_fit(p0.source,expected_model=m.pin(),expected_source=p0.pin())
        with self.assertRaises(ValueError):m.predict(s,expected_session=s.pin())
