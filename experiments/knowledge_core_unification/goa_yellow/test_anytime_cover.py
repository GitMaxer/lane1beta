import unittest
from dataclasses import replace
from itertools import combinations
try:
    from .operators import CompatibilityGraph
    from .anytime_cover import *
except ImportError:
    from operators import CompatibilityGraph
    from anytime_cover import *

class TestAnytimeCover(unittest.TestCase):
    def test_exhaustive(self):
        for n in range(6):
            ids=tuple(str(v) for v in range(n));pairs=list(combinations(ids,2))
            for em in range(1<<len(pairs)):
                edges=[e for i,e in enumerate(pairs) if em>>i&1]
                g=CompatibilityGraph.from_edges(ids,edges)
                eset=set(edges)
                oracle=max((len(vs) for k in range(n+1) for vs in combinations(ids,k)
                            if all(e in eset for e in combinations(vs,2))),default=0)
                for b in (0,1,7,13,31,53,97,9999):
                    r=partial_cover(g,b)
                    a=audit_cover(g,r,audit_reserve(n)+100,solver_budget=b)
                    self.assertTrue(a.ok)
                    self.assertLessEqual(r.lower,oracle);self.assertLessEqual(oracle,r.upper)
                    self.assertLessEqual(r.work,b)
                    for cut in (0,max(0,a.work-1),a.work):
                        q=audit_cover(g,r,cut,solver_budget=b)
                        self.assertEqual(q.ok,cut==a.work)
                        self.assertLessEqual(q.work,cut)
                self.assertTrue(audited_cover(g,10000).ok)
    def test_tamper(self):
        g=CompatibilityGraph.from_edges(('a','b','c','d'),(('a','b'),))
        r=partial_cover(g,1000)
        for t in (replace(r,upper=0),replace(r,clique=15,lower=4),
                  replace(r,classes=(3,)),replace(r,classes=(12,12)),
                  replace(r,classes=(16,)),replace(r,lower=0)):
            self.assertFalse(audit_cover(g,t,1000,solver_budget=1000).ok)

    def test_escrow_all_cutoffs(self):
        for n in range(5):
            ids=tuple(str(v) for v in range(n));pairs=list(combinations(ids,2))
            for em in range(1<<len(pairs)):
                edges=[e for i,e in enumerate(pairs) if em>>i&1]
                g=CompatibilityGraph.from_edges(ids,edges)
                eset=set(edges)
                oracle=max(len(vs) for k in range(n+1) for vs in combinations(ids,k)
                          if all(e in eset for e in combinations(vs,2)))
                for b in range(0,200):
                    r=audited_cover_escrow(g,b)
                    self.assertLessEqual(r.work,b)
                    if b>=33:
                        self.assertTrue(r.ok)
                        self.assertLessEqual(r.audit.lower,oracle)
                        self.assertGreaterEqual(r.audit.upper,oracle)
                    else:self.assertFalse(r.ok)
