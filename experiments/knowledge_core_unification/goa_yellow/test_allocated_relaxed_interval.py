import unittest,random
from itertools import product
from dataclasses import replace
try:
    from .allocated_relaxed_interval import allocated_graph_interval,seed_clique,_audit_seed,_qualified_allocated,ROUTES,full_cover_first_cap
    from .direct_relaxed_interval import direct_upper
    from .test_direct_relaxed_interval import make,exact
    from .benchmark_degree_sum_cache import make_fixture,FAMILIES,load_actual,brute
except ImportError:
    from allocated_relaxed_interval import allocated_graph_interval,seed_clique,_audit_seed,_qualified_allocated,ROUTES,full_cover_first_cap
    from direct_relaxed_interval import direct_upper
    from test_direct_relaxed_interval import make,exact
    from benchmark_degree_sum_cache import make_fixture,FAMILIES,load_actual,brute

class TestAllocation(unittest.TestCase):
    def test_all_ternary_cutoff(self):
        for n in range(5):
            for states in product(range(3),repeat=n*(n-1)//2):
                g=make(n,states)
                for k,num,den in ((3,None,None),(None,2,3)):
                    truth=exact(g,k,num,den)
                    for route in ROUTES:
                        for cap in (0,25,50,100,250,1000):
                            z=allocated_graph_interval(g,cap,k=k,numerator=num,denominator=den,route=route);r=z.result
                            self.assertLessEqual(r.work,cap)
                            if r.ok:self.assertLessEqual(z.seed_size,r.L);self.assertLessEqual(r.L,truth);self.assertGreaterEqual(r.U,truth)
    def test_multiword_cover_cap(self):
        rng=random.Random(109139)
        for n in (1,8,64,65,128,512):
            g=make(n,tuple(rng.choices(range(3),weights=(4,5,1),k=n*(n-1)//2)))
            w=max(1,(n+63)//64)
            for k,num,den in ((3,None,None),(None,2,3)):
                r=direct_upper(g,full_cover_first_cap(n,w),k=k,numerator=num,denominator=den);self.assertTrue(r.ok)
                # Compare complete class traversal at a generous cap.
                s=direct_upper(g,10**8,k=k,numerator=num,denominator=den);self.assertEqual(r.classes,s.classes)
                for cap in (30,50,100,500,5000,20000):
                    for mode in ROUTES:
                        a=allocated_graph_interval(g,cap,k=k,numerator=num,denominator=den,route=mode);self.assertLessEqual(a.result.work,cap)
            c=seed_clique(g,100000);self.assertTrue(c.ok)
            self.assertTrue(_audit_seed(g,c.mask,c.witness,100000)[0])
            self.assertFalse(_audit_seed(g,c.mask,tuple('x' for _ in c.witness),100000)[0])
    def test_actual(self):
        h,oracle,R,B,E,V=load_actual()
        for seed in (109141,109147):
            for n in (8,12):
                for f in FAMILIES:
                    w,v,eb=make_fixture(h,R,B,E,n,f,seed)
                    p=oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
                    for k,num,den in ((3,None,None),(None,2,3)):
                        truth=brute(p,{'k':k} if k else {'numerator':num,'denominator':den})
                        for cap in (500,1000,5000,100000):
                            z=_qualified_allocated(w,v,eb,'owner',cap,k,num,den,'cost_cap',V);r=z.result
                            self.assertLessEqual(r.work,cap)
                            if r.ok:self.assertLessEqual(r.L,truth);self.assertGreaterEqual(r.U,truth)
                    self.assertFalse(_qualified_allocated(w,replace(v,generation='stale'),eb,'owner',100000,3,None,None,'cost_cap',V).result.ok)
if __name__=='__main__':unittest.main()
