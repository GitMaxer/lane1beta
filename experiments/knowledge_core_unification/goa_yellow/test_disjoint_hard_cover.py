import unittest,random
from itertools import product
from types import SimpleNamespace
from dataclasses import replace
try:
    from .disjoint_hard_cover import _disjoint_upper,_audit_disjoint,_qualified_disjoint,MODES
    from .hard_relaxed_cover import functional_hard
    from .test_direct_relaxed_interval import make,exact
    from .benchmark_disjoint_hard_cover import make_fixture,FAMILIES,load_actual,brute
except ImportError:
    from disjoint_hard_cover import _disjoint_upper,_audit_disjoint,_qualified_disjoint,MODES
    from hard_relaxed_cover import functional_hard
    from test_direct_relaxed_interval import make,exact
    from benchmark_disjoint_hard_cover import make_fixture,FAMILIES,load_actual,brute

class TestDisjoint(unittest.TestCase):
    def test_ternary_cutoff(self):
        for n in range(5):
            for states in product(range(3),repeat=n*(n-1)//2):
                g=make(n,states)
                for k,num,den in ((3,None,None),(None,2,3)):
                    truth=exact(g,k,num,den)
                    for cap in (0,10,75,200,1000):
                        u=_disjoint_upper(g,None,cap,k,num,den,'greedy_disjoint');self.assertLessEqual(u.total,cap)
                        if u.ok:self.assertGreaterEqual(u.upper,truth)
    def test_mixed_disjoint_and_tamper(self):
        # Hard value bundles 2,2 and remaining 6 pairwise unknown rows;
        # k3 upper 2+3=5, stronger than hard-only8 or positive-only bound.
        vals=(0,0,1,1,None,None,None,None,None,None);n=len(vals)
        states=[(1 if vals[i]==vals[j] else 2) if vals[i] is not None and vals[j] is not None else 0 for i in range(n) for j in range(i+1,n)]
        g=make(n,tuple(states));view=SimpleNamespace(edges=tuple(SimpleNamespace(id=str(i),functional=v is not None,subject='x',predicate='f',object=str(v)) for i,v in enumerate(vals)))
        hard=functional_hard(g,view,10000);self.assertEqual(hard.upper,8)
        u=_disjoint_upper(g,view,10000,3,None,None,'functional_disjoint');self.assertTrue(u.ok);self.assertEqual(u.upper,5)
        self.assertTrue(_audit_disjoint(g,hard,u.classes,u.trace,u.upper,10000,3,None,None)[0])
        self.assertFalse(_audit_disjoint(g,hard,(17,),(),hard.upper,10000,3,None,None)[0])
        self.assertFalse(_audit_disjoint(g,hard,(48,96),(),hard.upper,10000,3,None,None)[0])
        for cap in range(u.total+1):
            z=_disjoint_upper(g,view,cap,3,None,None,'functional_disjoint');self.assertLessEqual(z.total,cap)
            if z.ok:self.assertGreaterEqual(z.upper,exact(g,3,None,None))
    def test_actual(self):
        h,oracle,R,B,E,V=load_actual()
        for seed in (111141,111147):
            for n in (12,):
                for f in FAMILIES:
                    w,v,eb=make_fixture(h,R,B,E,n,f,seed)
                    p=oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
                    for k,num,den in ((3,None,None),(None,2,3)):
                        truth=brute(p,{'k':k} if k else {'numerator':num,'denominator':den})
                        for cap in (500,1000,5000,100000):
                            for mode in MODES:
                                z=_qualified_disjoint(w,v,eb,'owner',cap,k,num,den,mode,V);self.assertLessEqual(z.work,cap)
                                if z.ok:self.assertLessEqual(z.L,truth);self.assertGreaterEqual(z.U,truth)
                    self.assertFalse(_qualified_disjoint(w,replace(v,generation='stale'),eb,'owner',100000,3,None,None,'functional_disjoint',V).ok)
if __name__=='__main__':unittest.main()
