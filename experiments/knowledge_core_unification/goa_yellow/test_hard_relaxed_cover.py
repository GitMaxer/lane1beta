import unittest,random
from itertools import product
from dataclasses import replace
from types import SimpleNamespace
try:
    from .hard_relaxed_cover import greedy_hard,functional_hard,_hard_audit,_composite_upper,_qualified_hard_interval,MODES
    from .test_direct_relaxed_interval import make,exact
    from .benchmark_degree_sum_cache import make_fixture,FAMILIES,load_actual,brute
except ImportError:
    from hard_relaxed_cover import greedy_hard,functional_hard,_hard_audit,_composite_upper,_qualified_hard_interval,MODES
    from test_direct_relaxed_interval import make,exact
    from benchmark_degree_sum_cache import make_fixture,FAMILIES,load_actual,brute

class TestHardCover(unittest.TestCase):
    def test_all_ternary(self):
        for n in range(5):
            for states in product(range(3),repeat=n*(n-1)//2):
                g=make(n,states)
                for k,num,den in ((3,None,None),(None,2,3)):
                    truth=exact(g,k,num,den)
                    for cap in (0,10,75,200,1000):
                        for mode in ('greedy_hard','greedy_combined'):
                            u=_composite_upper(g,None,cap,k,num,den,mode);self.assertLessEqual(u.total,cap)
                            if u.ok:self.assertGreaterEqual(u.upper,truth)
    def test_functional_partition_and_tamper(self):
        # Three values with multiplicity 2,1,2. All cross-object pairs hard.
        values=(0,0,1,2,2);g=make(5,tuple(2 if values[i]!=values[j] else 1 for i in range(5) for j in range(i+1,5)))
        view=SimpleNamespace(edges=tuple(SimpleNamespace(id=str(i),functional=True,subject='x',predicate='f',object=str(obj)) for i,obj in enumerate(values)))
        full=functional_hard(g,view,10000);self.assertTrue(full.ok);self.assertEqual(full.upper,2)
        for cap in range(full.total+1):
            z=functional_hard(g,view,cap);self.assertLessEqual(z.total,cap)
            if z.ok:self.assertGreaterEqual(z.upper,2)
        for part,U in ((((3,6),),2),(((3,4),(1,8)),2),(((1,2),),4),(((3,4,24),),1)):
            self.assertFalse(_hard_audit(g,part,U,10000)[0])
    def test_multiword_cutoff(self):
        rng=random.Random(110139)
        for n in (1,8,64,65,128,512):
            g=make(n,tuple(rng.choices(range(3),weights=(4,4,2),k=n*(n-1)//2)))
            for cap in (0,10,25,100,500,5000,20000):
                z=greedy_hard(g,cap);self.assertLessEqual(z.total,cap)
                if z.ok:self.assertTrue(_hard_audit(g,z.partitions,z.upper,100000)[0])
    def test_actual(self):
        h,oracle,R,B,E,V=load_actual()
        for seed in (110141,110147):
            for n in (8,12):
                for f in FAMILIES:
                    w,v,eb=make_fixture(h,R,B,E,n,f,seed)
                    p=oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
                    for k,num,den in ((3,None,None),(None,2,3)):
                        truth=brute(p,{'k':k} if k else {'numerator':num,'denominator':den})
                        for cap in (500,1000,5000,100000):
                            for mode in MODES:
                                z=_qualified_hard_interval(w,v,eb,'owner',cap,k,num,den,mode,V);self.assertLessEqual(z.work,cap)
                                if z.ok:self.assertLessEqual(z.L,truth);self.assertGreaterEqual(z.U,truth)
                    self.assertFalse(_qualified_hard_interval(w,replace(v,generation='stale'),eb,'owner',100000,3,None,None,'functional_combined',V).ok)
if __name__=='__main__':unittest.main()
