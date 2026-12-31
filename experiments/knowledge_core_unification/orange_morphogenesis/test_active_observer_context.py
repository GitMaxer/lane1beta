import unittest
from dataclasses import replace
from hashlib import sha256
import numpy as np
from .active_observer_context import ACTIONS,MeasuredSigns,ActiveObserverContext
def p(group,a,v,source=None,raw=None):
    s=source or f'{group}:{a}'
    return MeasuredSigns(s,group,a,raw or sha256(s.encode()).hexdigest(),(v,)*6)
class TestActiveObserverContext(unittest.TestCase):
    def setUp(self):
        self.fit=[p(g,a,(0 if a==8 else sign)) for g,sign in (('fit-a',1),('fit-b',-1))for a in ACTIONS]
        self.m=ActiveObserverContext(self.fit,noise=.25);self.s=self.m.start('held',(7,8),(9,10),expected_model=self.m.pin())
    def test_exact_target_information(self):
        m,s=self.m,self.s;q=s.pin();a=m.scores(s,expected_session=q)
        self.assertGreater(a[7][0],.1);self.assertAlmostEqual(a[8][0],0.);self.assertEqual(m.choose(s,expected_session=q),7)
        before=m.predict(s,expected_session=q)
        n=m.observe(s,p('held',7,1),expected_session=q,requested_action=7)
        after=m.predict(n,expected_session=n.pin())
        self.assertTrue(np.all(after[...,2]>before[...,2]));self.assertTrue(np.allclose(after.sum(-1),1.))
        with self.assertRaises(ValueError):m.predict(n,expected_session=q)
        np.testing.assert_array_equal(m.predict(s,expected_session=q),before) # immutable branching
    def test_group_content_and_target_barrier(self):
        m,s=self.m,self.s
        for obs,a in ((p('other',7,1),7),(p('held',9,1),9),(p('held',7,1),8),(p('held',7,1,raw=self.fit[0].content),7)):
            with self.assertRaises(ValueError):m.observe(s,obs,expected_session=s.pin(),requested_action=a)
        n=m.observe(s,p('held',7,1),expected_session=s.pin(),requested_action=7)
        with self.assertRaises(ValueError):m.observe(n,p('held',7,-1,source='new'),expected_session=n.pin(),requested_action=7)
        with self.assertRaises(ValueError):m.start('fit-a',(7,),(9,),expected_model=m.pin())
        with self.assertRaises(ValueError):m.start('new',(7,),(7,),expected_model=m.pin())
        with self.assertRaises(AttributeError):m.noise=.9
    def test_revoke(self):
        m,s=self.m,self.s;p0=self.fit[0];m.withdraw_fit(p0.source,expected_model=m.pin(),expected_source=p0.pin())
        with self.assertRaises(ValueError):m.predict(s,expected_session=s.pin())
        with self.assertRaises(ValueError):m.choose(s,expected_session=s.pin())
