import unittest,random
from itertools import product,combinations
from types import SimpleNamespace
try:
    from .relaxed_cover_interval import _local,_audit,relaxed_cover,WeightedCover,_qualified_interval
    from .grouped_fact_masks import _Meter
    from .benchmark_degree_sum_cache import make_fixture,FAMILIES,load_actual,brute
except ImportError:
    from relaxed_cover_interval import _local,_audit,relaxed_cover,WeightedCover,_qualified_interval
    from grouped_fact_masks import _Meter
    from benchmark_degree_sum_cache import make_fixture,FAMILIES,load_actual,brute

def quotient(caps,rows):
    groups=[];i=0
    for a in caps:groups.append(tuple(range(i,i+a)));i+=a
    return SimpleNamespace(groups=tuple(groups),rows=tuple(rows),ids=tuple(map(str,range(i))),size=len(caps))

class TestRelaxedCover(unittest.TestCase):
    def test_exact_local_integer_formula(self):
        for r in range(1,6):
            for caps in product(range(1,4),repeat=r):
                for A in range(6):
                    expect=max(sum(x) for x in product(*(range(a+1) for a in caps)) if all(sum(x)-c<=A for c in x if c))
                    self.assertEqual(_local(tuple(sorted(caps,reverse=True)),A,_Meter(10000,r)),expect)
    def test_exhaustive_small_and_cutoffs(self):
        for n in range(1,5):
            pairs=tuple(combinations(range(n),2))
            for em in range(1<<len(pairs)):
                rows=[0]*n
                for j,(a,b) in enumerate(pairs):
                    if em>>j&1:rows[a]|=1<<b;rows[b]|=1<<a
                for caps in product(range(1,3),repeat=n):
                    q=quotient(caps,rows)
                    for k,num,den in ((3,None,None),(None,2,3)):
                        def valid(x):
                            s=sum(x);A=2 if k else max(0,(s-1)//3)
                            return all(sum(v for j,v in enumerate(x) if j!=i and not(rows[i]>>j&1))<=A for i,c in enumerate(x) if c)
                        truth=max(sum(x) for x in product(*(range(a+1) for a in caps)) if valid(x))
                        for budget in (0,3+n,150,500,2000):
                            z=relaxed_cover(q,budget,k=k,numerator=num,denominator=den);self.assertLessEqual(z.work,budget)
                            if z.ok:
                                self.assertLessEqual(truth,z.certificate.upper)
                                self.assertTrue(_audit(q,z.certificate,100000,k,num,den)[0])
    def test_tamper_iterative_and_multiword(self):
        q=quotient((2,)*8,(0,)*8)
        z=relaxed_cover(q,100000,numerator=2,denominator=3)
        self.assertTrue(z.ok);self.assertGreater(len(z.certificate.trace),1)
        self.assertEqual(z.certificate.upper,2)
        for cert in (WeightedCover((3,6),(),16),WeightedCover((1,),(),16),WeightedCover(z.certificate.classes,(1,),1),WeightedCover(z.certificate.classes,z.certificate.trace,1)):
            self.assertFalse(_audit(q,cert,100000,None,2,3)[0])
        q2=quotient((1,1),(2,1));self.assertFalse(_audit(q2,WeightedCover((3,),(),2),1000,3,None,None)[0])
        q3=quotient((1,)*65,(0,)*65)
        for cap in range(0,6000,19):
            r=relaxed_cover(q3,cap,k=3);self.assertLessEqual(r.work,cap)
            if r.ok:self.assertGreaterEqual(r.certificate.upper,3)
    def test_fresh_actual(self):
        h,oracle,R,B,E,V=load_actual()
        for seed in (107121,107127):
            for n in (8,12):
                for f in FAMILIES:
                    w,v,eb=make_fixture(h,R,B,E,n,f,seed)
                    p=oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
                    for k,num,den in ((3,None,None),(None,2,3)):
                        truth=brute(p,{'k':k} if k else {'numerator':num,'denominator':den})
                        for cap in (1000,10000,100000):
                            z=_qualified_interval(w,v,eb,'owner',cap,k,num,den,V);self.assertLessEqual(z.work,cap)
                            if z.ok:
                                self.assertLessEqual(z.L,truth);self.assertGreaterEqual(z.U,truth)
                                self.assertEqual(z.epistemic_kind,'hypothesis')
                                if z.independently_optimal:self.assertEqual(z.L,truth)
if __name__=='__main__':unittest.main()
