import unittest
from dataclasses import replace
from hashlib import sha256
import numpy as np
from .conditional_observer_geometry import MeasuredDelta,ACTIONS
from .anonymous_transition_discovery import AnonymousGraphDiscovery,HYPOTHESES,_P,score_all
from .transition_graph_prior import transition_prior,HAPT_EDGES

def data(prefix,edges):
    out=[]
    for i in range(6):
        rng=np.random.default_rng(i+(100 if prefix=='c'else 0));v=rng.normal(size=(3,6))
        for a,s,t in edges:
            name=f'{prefix}:{i}:{a}';out.append(MeasuredDelta(name,f'{prefix}:{i}',a,sha256(name.encode()).hexdigest(),tuple(map(float,v[t]-v[s]))))
    return out
class TestAnonymousDiscovery(unittest.TestCase):
    def setUp(self):
        edges=tuple((a,s,t)for a,(s,t)in zip(ACTIONS,[(2,0),(0,1),(1,0),(2,1),(0,2),(1,2)]))
        self.f=data('f',edges);self.c=data('c',edges);self.gold=tuple(map(int,(transition_prior(edges,strength=1.)[::6,::6]*2).ravel()))
    def test_exact_anonymous_graph(self):
        self.assertEqual(len(HYPOTHESES),60)
        np.testing.assert_allclose(_P@_P,_P,atol=1e-14)
        o=AnonymousGraphDiscovery(self.f,self.c);r=o.read(expected_lease=o.pin());self.assertIsNotNone(r);self.assertEqual(r.gram,self.gold);self.assertTrue(o.verify(r,expected_lease=o.pin()))
        self.assertFalse(o.verify(replace(r,execution_permitted=0),expected_lease=o.pin()))
        o.withdraw(self.f[0].source,expected_lease=o.pin(),expected_source=self.f[0].pin());self.assertFalse(o.verify(r,expected_lease=o.pin()))
    def test_independence_and_ambiguity(self):
        with self.assertRaises(ValueError):AnonymousGraphDiscovery(self.f,self.f)
        zero=[replace(p,values=(0.,)*6)for p in self.c]
        o=AnonymousGraphDiscovery(self.f,zero);self.assertIsNone(o.read(expected_lease=o.pin()))
        with self.assertRaises(AttributeError):del o._sealed
