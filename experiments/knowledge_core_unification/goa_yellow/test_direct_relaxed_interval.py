import unittest,random
from dataclasses import replace
from itertools import combinations
try:
    from .direct_relaxed_interval import direct_lower,direct_upper,_audit_lower,_upper_audit,_qualified_direct
    from .operators import CompatibilityGraph
    from .benchmark_degree_sum_cache import make_fixture,FAMILIES,load_actual,brute
except ImportError:
    from direct_relaxed_interval import direct_lower,direct_upper,_audit_lower,_upper_audit,_qualified_direct
    from operators import CompatibilityGraph
    from benchmark_degree_sum_cache import make_fixture,FAMILIES,load_actual,brute

def make(n,states):
    ids=tuple(str(i) for i in range(n));pairs=tuple(combinations(ids,2))
    return CompatibilityGraph.from_edges(ids,tuple(p for p,x in zip(pairs,states) if x==1),tuple(p for p,x in zip(pairs,states) if x==2))

def exact(g,k,num,den):
    result=0
    for mask in range(1<<g.size):
        s=mask.bit_count();d=max(0,s-k) if k else max(0,(num*(s-1)+den-1)//den)
        if all(not g.forbidden[i]&mask and (g.rows[i]&mask).bit_count()>=d for i in range(g.size) if mask>>i&1):result=max(result,s)
    return result

class TestDirectInterval(unittest.TestCase):
    def test_exhaustive_ternary(self):
        from itertools import product
        for n in range(5):
            for states in product(range(3),repeat=n*(n-1)//2):
                g=make(n,states)
                for k,num,den in ((3,None,None),(None,2,3)):
                    truth=exact(g,k,num,den)
                    for cap in (0,10,75,200,1000):
                        l=direct_lower(g,cap,k=k,numerator=num,denominator=den);u=direct_upper(g,cap,k=k,numerator=num,denominator=den)
                        self.assertLessEqual(l.total,cap);self.assertLessEqual(u.total,cap)
                        if l.ok:self.assertLessEqual(len(l.witness),truth)
                        if u.ok:self.assertGreaterEqual(u.upper,truth)
    def test_multiword_cutoffs_tamper(self):
        rng=random.Random(108117)
        for n in (1,8,64,65,128,512):
            g=make(n,tuple(rng.choices(range(3),weights=(4,5,1),k=n*(n-1)//2)))
            for k,num,den in ((3,None,None),(None,2,3)):
                for cap in (0,10,25,100,500,5000,20000):
                    l=direct_lower(g,cap,k=k,numerator=num,denominator=den);u=direct_upper(g,cap,k=k,numerator=num,denominator=den)
                    self.assertLessEqual(l.total,cap);self.assertLessEqual(u.total,cap)
                    if l.ok:self.assertTrue(_audit_lower(g,l.mask,l.witness,l.missing_pairs,100000,k,num,den)[0])
                    if u.ok:self.assertTrue(_upper_audit(g,u.classes,u.trace,u.upper,100000,k,num,den)[0])
        g=make(3,(0,0,2));self.assertFalse(_audit_lower(g,7,('0','1','2'),(('0','1'),('0','2'),('1','2')),1000,3,None,None)[0])
        g=make(3,(1,0,0));self.assertFalse(_upper_audit(g,(3,),(),3,1000,3,None,None)[0])
        self.assertFalse(_upper_audit(g,(5,6),(),3,1000,3,None,None)[0])
    def test_actual(self):
        h,oracle,R,B,E,V=load_actual()
        for seed in (108121,108127):
            for n in (8,12):
                for f in FAMILIES:
                    w,v,eb=make_fixture(h,R,B,E,n,f,seed)
                    p=oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
                    for k,num,den in ((3,None,None),(None,2,3)):
                        truth=brute(p,{'k':k} if k else {'numerator':num,'denominator':den})
                        for cap in (500,1000,5000,100000):
                            z=_qualified_direct(w,v,eb,'owner',cap,k,num,den,V);self.assertLessEqual(z.work,cap)
                            if z.ok:
                                self.assertLessEqual(z.L,truth);self.assertGreaterEqual(z.U,truth)
                                self.assertEqual(z.epistemic_kind,'hypothesis')
    def test_owner_view_refusal(self):
        h,oracle,R,B,E,V=load_actual();w,v,eb=make_fixture(h,R,B,E,8,FAMILIES[0],108131)
        for vv,owner in ((v,'foreign'),(replace(v,generation='stale'),'owner'),(replace(v,edges=v.edges[:-1]),'owner')):
            z=_qualified_direct(w,vv,eb,owner,100000,3,None,None,V);self.assertFalse(z.ok)
if __name__=='__main__':unittest.main()
