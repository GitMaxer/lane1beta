import unittest,random
from itertools import combinations
from dataclasses import replace
try:
    from .quotient_runs import *
    from .relaxed_quotient import _make_quotient,_verify_expansion,_Meter,qualified_relaxed_quotient
    from .test_grouped_fact_masks import load_actual,make_universe
    from .operators import CompatibilityGraph
except ImportError:
    from quotient_runs import *
    from quotient_runs import _qualified_run
    from relaxed_quotient import _make_quotient,_verify_expansion,_Meter,_qualified_relaxed_quotient
    from test_grouped_fact_masks import load_actual,make_universe
    from operators import CompatibilityGraph

PARAMS=({'k':3},{'numerator':2,'denominator':3})
class TestQuotientRuns(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h,o,r,b,e,v=load_actual();cls.h=h;cls.oracle=staticmethod(o);cls.Request=r;cls.Budget=b;cls.extract=staticmethod(e);cls.verify=staticmethod(v)
    def view(self,w,subjects=None):
        keys=tuple(f.key for f in w.facts if f.scope=='C');subjects=subjects or tuple(sorted({w.records[k].subject for k in keys}))
        req=self.Request('owner',w.version,'C',tuple(r.name for r in w.roles),1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
        eb=self.Budget(max_work_units=1000000,max_edges=128,max_nodes=128,max_seeds=64,max_roles=128,max_rows=128,max_lookups=512,max_role_checks=512)
        v=self.extract(w,req,eb,owner='owner');self.assertTrue(v.complete);return v,eb
    def run_mode(self,w,v,eb,route='always_run',cap=10**7,**param):
        if __package__:return qualified_relaxed_run_quotient(w,v,eb,owner='owner',total_budget=cap,route=route,**param)
        return _qualified_run(w,v,eb,'owner',cap,param.get('k'),param.get('numerator'),param.get('denominator'),route,self.verify)
    def old(self,w,v,eb,**param):
        if __package__:return qualified_relaxed_quotient(w,v,eb,owner='owner',total_budget=10**7,**param)
        return _qualified_relaxed_quotient(w,v,eb,'owner',10**7,param.get('k'),param.get('numerator'),param.get('denominator'),'count_pruned',self.verify)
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
    def test_authored_actual_old_parity_and_solver_oracle(self):
        entities,roles,facts=make_universe(self.h)
        for mask in range(1,1<<len(facts)):
            obs=tuple(x for i,x in enumerate(facts) if mask>>i&1);w=self.h.Map(entities,roles,obs);v,eb=self.view(w)
            for param in PARAMS:
                truth=self.brute(w,v,**param);opt=max(map(len,truth))
                old=self.old(w,v,eb,**param);r=self.run_mode(w,v,eb,**param);auto=self.run_mode(w,v,eb,'singleton_bypass',**param)
                self.assertTrue(old.ok and r.ok and auto.ok,(mask,param,r))
                self.assertEqual(r.quotient,old.quotient);self.assertEqual(len(r.search.witness),opt);self.assertEqual(len(auto.search.witness),opt)
                self.assertEqual(auto.route,'singleton_generic' if len({(e.source,e.subject,e.predicate,e.object) for e in v.edges})==len(v.edges) else 'run_quotient')
    def test_random_permuted_true_twins_and_tamper(self):
        rng=random.Random(102109)
        for _ in range(150):
            sizes=[rng.randrange(1,5) for i in range(rng.randrange(1,8))];n=sum(sizes)
            ids=tuple(f'v{i:03d}' for i in range(n));indices=list(range(n));rng.shuffle(indices);groups=[];start=0
            for c in sizes:groups.append(tuple(sorted(indices[start:start+c])));start+=c
            groups=tuple(sorted(groups,key=lambda g:g[0]));pos=[];hard=[]
            for g in groups:pos.extend((ids[a],ids[b]) for a,b in combinations(g,2))
            for a,b in combinations(groups,2):
                k=rng.randrange(3)
                if k:(pos if k==1 else hard).extend((ids[i],ids[j]) for i in a for j in b)
            graph=CompatibilityGraph.from_edges(ids,pos,hard);m=_Meter(100000,n)
            old=_make_quotient(graph,groups,tuple(None for _ in groups),m);_verify_expansion(graph,old,m)
            q,p=build_run_quotient(graph,groups,budget=100000);self.assertTrue(p.ok);self.assertEqual(q,old)
            if q.size>1:
                bad=replace(q,rows=(q.rows[0]^2,)+q.rows[1:]);self.assertFalse(verify_run_quotient(graph,bad,budget=100000).ok)
            self.assertFalse(verify_run_quotient(graph,replace(q,masks=(0,)*q.size),budget=100000).ok)
            self.assertFalse(verify_run_quotient(graph,replace(q,forbidden=(1,)*q.size),budget=100000).ok)
        # Nonuniform group sampling must be rejected by full expansion.
        g=CompatibilityGraph.from_edges(('a','b','c'),(('a','b'),('a','c')))
        q,p=build_run_quotient(g,((0,1),(2,)),budget=100000);self.assertIsNone(q);self.assertFalse(p.ok)
    def test_singleton_run_cost_and_bypass_cutoffs(self):
        for dense in (False,True):
            ids=tuple(f'v{i:03d}' for i in range(128));groups=tuple((i,) for i in range(128))
            es=tuple(combinations(ids,2)) if dense else tuple(zip(ids[:-1],ids[1:]));g=CompatibilityGraph.from_edges(ids,es)
            m=_Meter(10**7,128);q=_make_quotient(g,groups,tuple(None for _ in groups),m);_verify_expansion(g,q,m)
            r,p=build_run_quotient(g,groups,budget=10**7);self.assertTrue(p.ok);self.assertEqual(r,q);self.assertEqual(p.runs,1);self.assertLess(p.work,m.work)
        entities,roles,facts=make_universe(self.h);w=self.h.Map(entities,roles,facts);v,eb=self.view(w)
        truth=self.brute(w,v,k=3);full=self.run_mode(w,v,eb,'singleton_bypass',k=3)
        for cap in range(0,full.work+1,max(1,full.work//100)):
            q=self.run_mode(w,v,eb,'singleton_bypass',cap,k=3);self.assertLessEqual(q.work,cap)
            if q.ok:self.assertIn(q.search.witness,truth)
        for bad in (replace(v,owner='wrong'),replace(v,complete=False),replace(v,edges=v.edges[:-1]),replace(v,scope_version='wrong')):
            q=self.run_mode(w,bad,eb,'singleton_bypass',k=3);self.assertFalse(q.ok)

    def test_multiword_representative_runs(self):
        rng=random.Random(102117)
        for sizes in ([2]*70,[1]*70+[3]*20,[3,1,2,1]*30):
            n=sum(sizes);ids=tuple(f'v{i:04d}' for i in range(n));indices=list(range(n));rng.shuffle(indices);groups=[];start=0
            for c in sizes:groups.append(tuple(sorted(indices[start:start+c])));start+=c
            groups=tuple(sorted(groups,key=lambda g:g[0]));pos=[];hard=[]
            for g in groups:pos.extend((ids[a],ids[b]) for a,b in combinations(g,2))
            for a,b in combinations(groups,2):
                k=rng.randrange(3)
                if k:(pos if k==1 else hard).extend((ids[i],ids[j]) for i in a for j in b)
            graph=CompatibilityGraph.from_edges(ids,pos,hard);m=_Meter(10**8,n);old=_make_quotient(graph,groups,tuple(None for _ in groups),m);_verify_expansion(graph,old,m)
            q,p=build_run_quotient(graph,groups,budget=10**8);self.assertTrue(p.ok);self.assertEqual(q,old)
