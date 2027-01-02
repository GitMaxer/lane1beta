import unittest
import numpy as np
from .supplied_relation_composition import *
class TestComposition(unittest.TestCase):
    def test_chart(self):
        t={(0,1):frozenset({2}),(2,0):frozenset({1}),(1,0):frozenset({2}),(0,2):frozenset({0})}
        self.assertEqual(chart_set((0,1,0),t,True),frozenset({1}))
        self.assertEqual(chart_set((0,1,0),t),frozenset({0,1}))
    def test_identity(self):
        self.assertEqual(cancel_identity((0,1,2,3),(0,1,2,1,3)),(0,3))
        self.assertEqual(cancel_identity((0,1),(0,1,0)),())
    def test_prob(self):
        r=np.random.default_rng(42);T=softmax(r.normal(size=(4,4,4)),axis=2)
        for k in (1,2,5):
            p=tuple(range(k)) if k<=4 else (0,1,2,3,0)
            for left in (True,False):self.assertAlmostEqual(chart_prob(p,T,left).sum(),1.)
    def test_fit(self):
        tri=((0,1,2),(1,2,3),(2,3,0),(3,0,1))
        for mode in ('product','additive','flat'):
            t,q=fit_local(tri,4,3,mode,.01,1,maxiter=100);T=tensor(t,4,3,mode);self.assertEqual(T.shape,(4,4,4));self.assertTrue(np.allclose(T.sum(axis=2),1.))
    def test_inverse(self):
        a=inverse_aug(((0,1,2),),(1,0,2));self.assertEqual(a,((0,1,2),))
        a=inverse_aug(((0,0,2),),(1,0,2));self.assertIn((1,1,2),a)
    def test_split(self):
        rows=[Chain(str(i),(),tuple([i%4,0]if i<8 else[i%4,0,1]),(0,1,2),0,'r','male',())for i in range(16)]
        g=split_patterns(rows,1);p=[{r.path for r in a}for a in g]
        self.assertFalse(any(p[i]&p[j]for i in range(3)for j in range(i)))
    def test_inverse_closed_chart(self):
        inv=(1,0,2);T={(0,0):frozenset({2}),(1,1):frozenset({2}),(2,0):frozenset({0}),(1,2):frozenset({1})}
        for path in ((0,0),(0,0,0),(1,1,1),(0,1,2)):
            q=tuple(inv[a]for a in path[::-1]);self.assertEqual(chart_set(q,T),frozenset(inv[a]for a in chart_set(path,T)))
    def test_identity_no_new_edge(self):
        p=(0,1,2,3,4);ids=(0,1,2,1,3,4);q=cancel_identity(p,ids)
        self.assertEqual(q,(0,3,4));self.assertTrue(all(v in p for v in q))
