import unittest
from dataclasses import replace
from hashlib import sha256
import numpy as np
from .conditional_observer_geometry import ACTIONS,MeasuredDelta
from .calibrated_observer_geometry import CalibratedObserverGeometry
def p(g,a,v,raw=None):
    s=f'{g}:{a}';return MeasuredDelta(s,g,a,raw or sha256(s.encode()).hexdigest(),(float(v),)*6)
class TestCalibratedObserverGeometry(unittest.TestCase):
    def setUp(self):
        self.f=[p(f'f{i}',a,(i-2)*.4)for i in range(5)for a in ACTIONS];self.c=[p(f'c{i}',a,(i-2)*.4)for i in range(5)for a in ACTIONS];self.l=CalibratedObserverGeometry(self.f,self.c,(7,8,9),(10,11,12))
    def test_receipt_and_revocation(self):
        l=self.l;s=l.start('held',expected_lease=l.pin());a=l.choose(s,expected_session=s.pin());self.assertIsNotNone(a)
        q=l.observe(s,p('held',a,.8),expected_session=s.pin(),requested_action=a);r=l.predict(q,expected_session=q.pin());self.assertTrue(l.verify(q,r,expected_session=q.pin()));self.assertFalse(r.execution_permitted)
        self.assertFalse(l.verify(q,replace(r,execution_permitted=True),expected_session=q.pin()))
        self.assertFalse(l.verify(q,replace(r,probabilities=np.zeros_like(r.probabilities)),expected_session=q.pin()))
        base=l._model;base_session=q.base;before=base.predict(base_session,expected_session=base_session.pin());src=self.c[0]
        l.withdraw_cal(src.source,expected_lease=l.pin(),expected_source=src.pin());self.assertFalse(l.verify(q,r,expected_session=q.pin()));np.testing.assert_array_equal(base.predict(base_session,expected_session=base_session.pin()),before)
    def test_source_disjoint(self):
        l=self.l
        with self.assertRaises(ValueError):CalibratedObserverGeometry(self.f,self.c+[self.f[0]],(7,8,9),(10,11,12))
        with self.assertRaises(ValueError):l.start('c0',expected_lease=l.pin())
        s=l.start('held',expected_lease=l.pin());a=l.choose(s,expected_session=s.pin())
        with self.assertRaises(ValueError):l.observe(s,p('held',a,.8,raw=self.c[0].content),expected_session=s.pin(),requested_action=a)
