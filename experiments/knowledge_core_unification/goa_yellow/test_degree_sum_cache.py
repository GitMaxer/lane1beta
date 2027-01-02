import unittest,random
from itertools import combinations,product
from dataclasses import replace
try:
    from .degree_sum_cache import *
    from .cached_core_query import qualified_cached_core
    from .weighted_core_query import qualified_weighted_core
    from .grouped_fact_masks import _Meter,_Budget
    from .test_grouped_fact_masks import load_actual,make_universe
except ImportError:
    from degree_sum_cache import *
    from cached_core_query import _qualified_cached
    from weighted_core_query import _qualified_weighted
    from grouped_fact_masks import _Meter,_Budget
    from test_grouped_fact_masks import load_actual,make_universe

def snapshot(c):
    return (tuple(c.caps),c.total,c.active,c.compiled,c.positive,c.complement,tuple(c.sums))

def expected(rows,caps,i):return caps[i]-1+sum(x for j,x in enumerate(caps) if rows[i]>>j&1)

class TestDegreeSumCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h,o,r,b,e,v=load_actual();cls.h=h;cls.oracle=staticmethod(o);cls.Request=r;cls.Budget=b;cls.extract=staticmethod(e);cls.verify=staticmethod(v)
    def check_cache(self,c,rows):
        self.assertEqual(c.total,sum(c.caps));self.assertEqual(c.active,sum(1<<i for i,a in enumerate(c.caps) if a))
        self.assertEqual(c.compiled,c.positive|c.complement);self.assertEqual(c.positive&c.complement,0);self.assertEqual(c.compiled&~c.active,0)
        for i,a in enumerate(c.caps):
            if c.compiled>>i&1:
                if c.positive>>i&1:self.assertEqual(c.sums[i],sum(x for j,x in enumerate(c.caps) if rows[i]>>j&1))
                else:self.assertEqual(c.sums[i],sum(x for j,x in enumerate(c.caps) if j!=i and not(rows[i]>>j&1)))
    def test_exhaustive_small_graph_caps_and_decreases(self):
        for n in range(5):
            pairs=tuple(combinations(range(n),2));allmask=(1<<n)-1
            for em in range(1<<len(pairs)):
                rows=[0]*n
                for j,(a,b) in enumerate(pairs):
                    if em>>j&1:rows[a]|=1<<b;rows[b]|=1<<a
                nonadj=tuple(allmask&~r&~(1<<i) for i,r in enumerate(rows))
                for caps in product(range(3),repeat=n):
                    for mode in MODES:
                        m=_Meter(100000,n);stats=CacheStats();c=DegreeSumCache(rows,nonadj,list(caps),m,mode,stats)
                        for i,a in enumerate(caps):
                            if a and i%2==0:self.assertEqual(c.degree(i,m),expected(rows,c.caps,i))
                        self.check_cache(c,rows)
                        for i,a in enumerate(caps):
                            if a:
                                c.decrease(i,a-1,m);self.check_cache(c,rows)
                                for j,x in enumerate(c.caps):
                                    if x:self.assertEqual(c.degree(j,m),expected(rows,c.caps,j))
    def test_random_multiword_and_atomic_cutoffs(self):
        rng=random.Random(106117)
        for n in (1,8,64,65,128,256,512):
            for density in (.05,.5,.95):
                rows=[0]*n;allmask=(1<<n)-1
                for i,j in combinations(range(n),2):
                    if rng.random()<density:rows[i]|=1<<j;rows[j]|=1<<i
                nonadj=tuple(allmask&~r&~(1<<i) for i,r in enumerate(rows))
                caps=[rng.randrange(6) if rng.random()<.5 else 0 for _ in range(n)]
                for mode in MODES:
                    m=_Meter(10**8,n);stats=CacheStats();c=DegreeSumCache(rows,nonadj,caps.copy(),m,mode,stats)
                    inds=[i for i,a in enumerate(caps) if a];rng.shuffle(inds)
                    for i in inds[:min(20,len(inds))]:self.assertEqual(c.degree(i,m),expected(rows,c.caps,i))
                    for i in inds[:min(12,len(inds))]:
                        before=snapshot(c)
                        with self.assertRaises(_Budget):c.decrease(i,0,_Meter(0,n))
                        self.assertEqual(snapshot(c),before)
                        c.decrease(i,0,m);self.check_cache(c,rows)
                        active=[j for j,a in enumerate(c.caps) if a]
                        for j in rng.sample(active,min(8,len(active))):self.assertEqual(c.degree(j,m),expected(rows,c.caps,j))
        # Exact atomic threshold for partial compile and watcher updates.
        rows=(0b1110,0b0001,0b1001,0b0101);nonadj=tuple(15&~r&~(1<<i) for i,r in enumerate(rows))
        caps=[3,2,4,1]
        for mode in MODES:
            def create():
                m=_Meter(100000,4);c=DegreeSumCache(rows,nonadj,caps.copy(),m,mode,CacheStats())
                for i in (0,1,2):c.degree(i,m)
                return c
            c=create();m=_Meter(100000,4);c.degree(3,m);cost=m.work
            for cap in range(cost+1):
                c=create();before=snapshot(c);mm=_Meter(cap,4)
                try:c.degree(3,mm)
                except _Budget:self.assertEqual(snapshot(c),before);continue
                self.assertEqual(cap,cost)
            c=create();m=_Meter(100000,4);c.decrease(2,0,m);cost=m.work
            for cap in range(cost+1):
                c=create();before=snapshot(c);mm=_Meter(cap,4)
                try:c.decrease(2,0,mm)
                except _Budget:self.assertEqual(snapshot(c),before);continue
                self.assertEqual(cap,cost);self.check_cache(c,rows)
    def view(self,w,subjects=None):
        keys=tuple(f.key for f in w.facts if f.scope=='C');subjects=subjects or tuple(sorted({w.records[k].subject for k in keys}))
        req=self.Request('owner',w.version,'C',tuple(r.name for r in w.roles),1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
        eb=self.Budget(max_work_units=1000000,max_edges=128,max_nodes=128,max_seeds=64,max_roles=128,max_rows=128,max_lookups=512,max_role_checks=512)
        v=self.extract(w,req,eb,owner='owner');self.assertTrue(v.complete);return v,eb
    def run_mode(self,w,v,eb,solver,mode,cap=10**7,**param):
        if __package__:return qualified_cached_core(w,v,eb,owner='owner',total_budget=cap,route='always_run',solver=solver,sum_mode=mode,**param)
        return _qualified_cached(w,v,eb,'owner',cap,param.get('k'),param.get('numerator'),param.get('denominator'),'always_run',solver,mode,self.verify)
    def old(self,w,v,eb,solver,mode,**param):
        if __package__:return qualified_weighted_core(w,v,eb,owner='owner',total_budget=10**7,route='always_run',solver=solver,sum_mode=mode,**param)
        return _qualified_weighted(w,v,eb,'owner',10**7,param.get('k'),param.get('numerator'),param.get('denominator'),'always_run',solver,mode,self.verify)
    def brute(self,w,v,**param):
        n=len(v.edges);p=self.oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
        positive={frozenset(x) for x in p.compatible};hard={frozenset(x) for x in p.forbidden};out=set()
        for k in range(n+1):
            for vs in combinations(p.ids,k):
                pairs=tuple(frozenset(x) for x in combinations(vs,2))
                if any(x in hard for x in pairs):continue
                degrees=[sum(x in positive and a in x for x in pairs) for a in vs]
                yes=all(k-1-x<=2 for x in degrees) if 'k' in param else all(3*x>=2*(k-1) for x in degrees)
                if yes:out.add(vs)
        return out
    def test_authored_actual_old_parity(self):
        entities,roles,facts=make_universe(self.h)
        for mask in range(1,1<<len(facts)):
            obs=tuple(x for i,x in enumerate(facts) if mask>>i&1);w=self.h.Map(entities,roles,obs);v,eb=self.view(w)
            for solver,param in (('count',{'k':3}),('count',{'numerator':2,'denominator':3}),('support_delta',{'k':3})):
                truth=self.brute(w,v,**param)
                for mode in MODES:
                    old=self.old(w,v,eb,solver,mode,**param);r=self.run_mode(w,v,eb,solver,mode,**param)
                    self.assertTrue(old.ok and r.ok,(mask,solver,mode,r));self.assertTrue(r.search.complete)
                    self.assertEqual(r.search.witness,old.search.witness);self.assertEqual(len(r.search.witness),max(map(len,truth)))
    def test_random_actual_and_cutoffs(self):
        h=self.h;rng=random.Random(106119);entities={x:'T' for x in 'abcde'};roles=(h.Role('f','T','T',True),h.Role('r','T','T',False))
        for i in range(36):
            obs=[]
            for j in range(rng.randrange(1,11)):
                e=replace(rng.choice(obs),key=f'k{j:02d}') if j and rng.random()<.4 else h.Fact(f'k{j:02d}','C',rng.choice(tuple(entities)),rng.choice(roles).name,rng.choice(tuple(entities)),f's{rng.randrange(2)}')
                obs.append(e)
            w=h.Map(entities,roles,tuple(obs));v,eb=self.view(w)
            for solver,param in (('count',{'k':3}),('count',{'numerator':2,'denominator':3}),('support_delta',{'k':3})):
                truth=self.brute(w,v,**param);r=self.run_mode(w,v,eb,solver,'minimum',**param);self.assertTrue(r.ok);self.assertEqual(len(r.search.witness),max(map(len,truth)))
        entities,roles,facts=make_universe(h);w=h.Map(entities,roles,facts);v,eb=self.view(w)
        for solver,param in (('count',{'k':3}),('count',{'numerator':2,'denominator':3}),('support_delta',{'k':3})):
            truth=self.brute(w,v,**param);r=self.run_mode(w,v,eb,solver,'minimum',**param)
            for cap in range(0,r.work+1,max(1,r.work//64)):
                q=self.run_mode(w,v,eb,solver,'minimum',cap,**param);self.assertLessEqual(q.work,cap)
                if q.ok:self.assertIn(q.search.witness,truth)
        with self.assertRaises(ValueError):self.run_mode(w,v,eb,'support_delta','minimum',numerator=2,denominator=3)
