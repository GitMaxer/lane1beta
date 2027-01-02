import unittest,random
from dataclasses import replace
from itertools import combinations,product
try:
    from .weighted_core_sum import *
    from .weighted_core_query import qualified_weighted_core
    from .quotient_runs import qualified_relaxed_run_quotient
    from .kplex_support_delta import qualified_k3_support_delta
    from .grouped_fact_masks import _Meter,_Budget
    from .test_grouped_fact_masks import load_actual,make_universe
except ImportError:
    from weighted_core_sum import *
    from weighted_core_query import _qualified_weighted
    from quotient_runs import _qualified_run
    from kplex_support_delta import _qualified_delta
    from grouped_fact_masks import _Meter,_Budget
    from test_grouped_fact_masks import load_actual,make_universe

class TestWeightedCoreSum(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h,o,r,b,e,v=load_actual();cls.h=h;cls.oracle=staticmethod(o);cls.Request=r;cls.Budget=b;cls.extract=staticmethod(e);cls.verify=staticmethod(v)
    def verify_caps(self,rows,caps):
        n=len(rows);allmask=(1<<n)-1;nonadj=tuple(allmask&~r&~(1<<i) for i,r in enumerate(rows))
        m=_Meter(10**8,n);stats=SumStats();a=ActiveCaps(list(caps),m,stats)
        self.assertEqual(a.total,sum(caps));self.assertEqual(a.active,sum(1<<i for i,x in enumerate(caps) if x))
        for i,x in enumerate(caps):
            if not x:continue
            expected=x-1+sum(y for j,y in enumerate(caps) if rows[i]>>j&1)
            for mode in MODES:
                before=stats.terms;d=potential_degree(rows,nonadj,i,a,m,mode,stats)
                self.assertEqual(d,expected)
                p=(rows[i]&a.active).bit_count();c=(nonadj[i]&a.active).bit_count()
                self.assertEqual(stats.terms-before,min(p,c) if mode=='minimum' else p if mode=='positive' else c)
        return a,m,stats,nonadj
    def test_exhaustive_small_graph_caps(self):
        for n in range(5):
            pairs=tuple(combinations(range(n),2))
            for em in range(1<<len(pairs)):
                rows=[0]*n
                for j,(a,b) in enumerate(pairs):
                    if em>>j&1:rows[a]|=1<<b;rows[b]|=1<<a
                for caps in product(range(3),repeat=n):self.verify_caps(rows,caps)
    def test_random_multiword_updates_and_cutoff(self):
        rng=random.Random(105117)
        for n in (1,8,64,65,128,256,512):
            for density in (.05,.5,.95):
                rows=[0]*n
                for i,j in combinations(range(n),2):
                    if rng.random()<density:rows[i]|=1<<j;rows[j]|=1<<i
                caps=[rng.randrange(6) if rng.random()<.5 else 0 for _ in range(n)]
                a,m,stats,nonadj=self.verify_caps(rows,caps)
                inds=[i for i,x in enumerate(caps) if x];rng.shuffle(inds)
                for i in inds[:min(12,len(inds))]:
                    old=(a.total,a.active,tuple(a.caps));small=_Meter(0,n)
                    with self.assertRaises(_Budget):a.drop(i,small,stats)
                    self.assertEqual((a.total,a.active,tuple(a.caps)),old)
                    a.drop(i,m,stats);caps[i]=0;self.assertEqual(a.total,sum(caps));self.assertEqual(a.active,sum(1<<j for j,x in enumerate(caps) if x))
                    for j in rng.sample([k for k,x in enumerate(caps) if x],min(8,sum(x>0 for x in caps))):
                        expected=caps[j]-1+sum(x for k,x in enumerate(caps) if rows[j]>>k&1)
                        for mode in MODES:self.assertEqual(potential_degree(rows,nonadj,j,a,m,mode,stats),expected)
    def view(self,w,subjects=None):
        keys=tuple(f.key for f in w.facts if f.scope=='C');subjects=subjects or tuple(sorted({w.records[k].subject for k in keys}))
        req=self.Request('owner',w.version,'C',tuple(r.name for r in w.roles),1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
        eb=self.Budget(max_work_units=1000000,max_edges=128,max_nodes=128,max_seeds=64,max_roles=128,max_rows=128,max_lookups=512,max_role_checks=512)
        v=self.extract(w,req,eb,owner='owner');self.assertTrue(v.complete);return v,eb
    def run_mode(self,w,v,eb,solver,mode,cap=10**7,**param):
        if __package__:return qualified_weighted_core(w,v,eb,owner='owner',total_budget=cap,route='always_run',solver=solver,sum_mode=mode,**param)
        return _qualified_weighted(w,v,eb,'owner',cap,param.get('k'),param.get('numerator'),param.get('denominator'),'always_run',solver,mode,self.verify)
    def old(self,w,v,eb,solver,**param):
        if solver=='count':
            if __package__:return qualified_relaxed_run_quotient(w,v,eb,owner='owner',total_budget=10**7,route='always_run',**param)
            return _qualified_run(w,v,eb,'owner',10**7,param.get('k'),param.get('numerator'),param.get('denominator'),'always_run',self.verify)
        if __package__:return qualified_k3_support_delta(w,v,eb,owner='owner',total_budget=10**7)
        return _qualified_delta(w,v,eb,'owner',10**7,'delta_pruned',self.verify)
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
                truth=self.brute(w,v,**param);old=self.old(w,v,eb,solver,**param)
                self.assertTrue(old.ok)
                for mode in MODES:
                    r=self.run_mode(w,v,eb,solver,mode,**param);self.assertTrue(r.ok,(mask,solver,mode,r));self.assertTrue(r.search.complete)
                    self.assertEqual(r.search.witness,old.search.witness);self.assertEqual(len(r.search.witness),max(map(len,truth)))
    def test_random_actual_and_cutoffs(self):
        h=self.h;rng=random.Random(105119);entities={x:'T' for x in 'abcde'};roles=(h.Role('f','T','T',True),h.Role('r','T','T',False))
        for i in range(36):
            obs=[]
            for j in range(rng.randrange(1,11)):
                e=replace(rng.choice(obs),key=f'k{j:02d}') if j and rng.random()<.4 else h.Fact(f'k{j:02d}','C',rng.choice(tuple(entities)),rng.choice(roles).name,rng.choice(tuple(entities)),f's{rng.randrange(2)}')
                obs.append(e)
            w=h.Map(entities,roles,tuple(obs));v,eb=self.view(w)
            for solver,param in (('count',{'k':3}),('count',{'numerator':2,'denominator':3}),('support_delta',{'k':3})):
                truth=self.brute(w,v,**param);r=self.run_mode(w,v,eb,solver,'minimum',**param)
                self.assertTrue(r.ok);self.assertEqual(len(r.search.witness),max(map(len,truth)))
        entities,roles,facts=make_universe(h);w=h.Map(entities,roles,facts);v,eb=self.view(w)
        for solver,param in (('count',{'k':3}),('count',{'numerator':2,'denominator':3}),('support_delta',{'k':3})):
            truth=self.brute(w,v,**param);r=self.run_mode(w,v,eb,solver,'minimum',**param)
            for cap in range(0,r.work+1,max(1,r.work//64)):
                q=self.run_mode(w,v,eb,solver,'minimum',cap,**param);self.assertLessEqual(q.work,cap)
                if q.ok:self.assertIn(q.search.witness,truth)
        with self.assertRaises(ValueError):self.run_mode(w,v,eb,'support_delta','minimum',numerator=2,denominator=3)
