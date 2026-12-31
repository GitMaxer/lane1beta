import unittest
from dataclasses import replace
from .test_ranked_transition_discovery import data
from .ranked_transition_discovery import RankedTransitionDiscovery
from .compositional_graph_forecast import CompositionalGraphForecast,compose_plan
class TestCompositionForecast(unittest.TestCase):
    def setUp(self):
        self.f=data(23,13,'f');self.c=data(24,13,'c');self.owner=RankedTransitionDiscovery(self.f,self.c,seed=401,repetitions=127);self.r=self.owner.read(expected_lease=self.owner.pin())
    def test_graph_path_and_current_receipt(self):
        o,r=self.owner,self.r;self.assertIsNotNone(r)
        p=compose_plan(o,r,7,expected_graph=o.pin());edges={a:(s,t)for a,s,t in r.anonymous_edges};q1,q2=p.query
        self.assertEqual(edges[q1][1],edges[q2][0]);self.assertEqual((edges[q1][0],edges[q2][1]),edges[7]);self.assertFalse(p.execution_permitted)
        l=CompositionalGraphForecast(o,r,self.f,self.c,7,expected_graph=o.pin());s=l.start('held',expected_lease=l.pin());a=l.predict(s,expected_lease=l.pin(),expected_session=s.pin());self.assertTrue(l.verify(s,a,expected_lease=l.pin(),expected_session=s.pin()));self.assertFalse(l.verify(s,replace(a,execution_permitted=0),expected_lease=l.pin(),expected_session=s.pin()))
        o.withdraw(self.c[0].source,expected_lease=o.pin(),expected_source=self.c[0].pin());self.assertFalse(l.verify(s,a,expected_lease=l.pin(),expected_session=s.pin()))
    def test_fit_cal_role_and_rank(self):
        with self.assertRaises(ValueError):CompositionalGraphForecast(self.owner,self.r,self.c,self.f,7,expected_graph=self.owner.pin())
        f=data(23,68,'f');c=data(24,68,'c');o=RankedTransitionDiscovery(f,c,seed=401,repetitions=127);r=o.read(expected_lease=o.pin());self.assertIsNotNone(r);self.assertEqual(r.rank,3)
        with self.assertRaises(ValueError):compose_plan(o,r,7,expected_graph=o.pin())
