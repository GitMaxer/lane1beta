import unittest,random
from itertools import combinations
from dataclasses import replace
try:
    from .source_diversity import *
    from .source_diversity import _Entry,_weighted_control,_Meter,_Budget
    from .test_grouped_fact_masks import load_actual,make_universe
    from .benchmark_source_diversity import call,make_fixture
    from .operators import CompatibilityGraph
except ImportError:
    from source_diversity import *
    from source_diversity import _Entry,_weighted_control,_Meter,_Budget,_audit_source_witness
    from test_grouped_fact_masks import load_actual,make_universe
    from benchmark_source_diversity import call,make_fixture
    from operators import CompatibilityGraph

class TestSourceDiversity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h,o,r,b,e,v=load_actual();cls.h=h;cls.oracle=staticmethod(o);cls.Request=r;cls.Budget=b;cls.extract=staticmethod(e);cls.verify=staticmethod(v)
    def view(self,w,subjects=None):
        keys=tuple(f.key for f in w.facts if f.scope=='C');subjects=subjects or tuple(sorted({w.records[k].subject for k in keys}))
        req=self.Request('owner',w.version,'C',tuple(r.name for r in w.roles),1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
        eb=self.Budget(max_work_units=100000,max_edges=64,max_nodes=64,max_seeds=32,max_rows=64,max_lookups=128,max_role_checks=128)
        v=self.extract(w,req,eb,owner='owner');self.assertTrue(v.complete);return v,eb
    def source_call(self,w,v,eb,utilities,mode='theorem',cap=10**8):return call(w,v,eb,utilities,cap,mode,self.verify)
    def brute(self,w,v,utilities):
        n=len(v.edges);p=self.oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
        lookup={e.id:e for e in v.edges};weights=dict(utilities);allowed={frozenset(x) for x in p.compatible}
        return max(sum(weights[a] for a in {lookup[x].source for x in vs}) for k in range(n+1) for vs in combinations(p.ids,k)
                   if all(frozenset(x) in allowed for x in combinations(vs,2)))
    def test_authored_actual_exhaustive_subsets(self):
        entities,roles,facts=make_universe(self.h)
        for mask in range(1,1<<len(facts)):
            obs=tuple(x for i,x in enumerate(facts) if mask>>i&1);w=self.h.Map(entities,roles,obs);v,eb=self.view(w)
            utilities=tuple((s,(mask+i)%4) for i,s in enumerate(sorted({e.source for e in v.edges})))
            optimum=self.brute(w,v,utilities)
            for mode in MODES:
                r=self.source_call(w,v,eb,utilities,mode)
                self.assertTrue(r.ok,(mode,mask,r));self.assertEqual(r.upper_bound,optimum)
                if mode!='greedy':self.assertEqual(r.objective,optimum)
    def test_fresh_actual_brute(self):
        rng=random.Random(61013)
        for i in range(40):
            n=rng.randrange(2,11);f=rng.choice(('sparse','dense','forbidden_heavy','typed_chain','mixed','duplicate_source','multi_source_proposition'))
            w,v,eb,utilities=make_fixture(self.h,self.Request,self.Budget,self.extract,n,f,61017+i)
            truth=self.brute(w,v,utilities)
            for mode in MODES:
                r=self.source_call(w,v,eb,utilities,mode)
                self.assertTrue(r.ok);self.assertEqual(r.upper_bound,truth)
                if mode!='greedy':self.assertEqual(r.objective,truth)
    def test_source_duplicates_conflicts_ties_and_zero(self):
        h=self.h;entities={'x':'T','y':'T','z':'T','q':'T'};roles=(h.Role('f','T','T',True),h.Role('r','T','T',False))
        facts=tuple(h.Fact(k,'C',s,p,o,src) for k,s,p,o,src in (
            ('a','x','f','y','s1'),('b','x','f','y','s1'),('c','x','f','y','s2'),
            ('d','x','f','z','s1'),('e','x','f','z','s3'),('f','x','r','q','s1'),
            ('g','x','r','z','s1'),('h','y','r','x','s1'),('i','x','f','y','zero')))
        w=h.Map(entities,roles,facts);v,eb=self.view(w)
        u=(('s1',4),('s2',7),('s3',7),('zero',0))
        for mode in ('theorem','sorted_reference'):
            r=self.source_call(w,v,eb,u,mode)
            self.assertTrue(r.ok);self.assertEqual(r.witness,('a','c'));self.assertEqual(r.objective,11)
            z=self.source_call(w,v,eb,tuple((s,0) for s,_ in u),mode)
            self.assertTrue(z.independently_optimal);self.assertEqual(z.witness,());self.assertEqual(z.objective,0)
        # Audit all groups; no phantom source or contradictory proposition.
        def audit(witness,score):
            if __package__:return audit_source_witness(w,v,eb,u,witness,score,owner='owner',total_budget=100000)
            return _audit_source_witness(w,v,eb,u,witness,score,'owner',100000,self.verify)
        a,_,_=audit(('a','c'),11);self.assertTrue(a.ok);self.assertEqual(a.exact_upper,11)
        for ids,score in ((('a','b'),8),(('a','e'),11),(('a','i'),4),(('a','c'),12),(('c','a'),11),(('bad',),7)):
            q,_,_=audit(ids,score);self.assertFalse(q.ok)
    def test_current_view_and_utility_refusal(self):
        entities,roles,facts=make_universe(self.h);w=self.h.Map(entities,roles,facts);v,eb=self.view(w)
        u=tuple((s,1) for s in sorted({e.source for e in v.edges}))
        for bad in (u[:-1],u+(('foreign',1),),u+(u[0],),((u[0][0],-1),)+u[1:],((u[0][0],True),)+u[1:],((u[0][0],1000001),)+u[1:]):
            r=self.source_call(w,v,eb,bad);self.assertFalse(r.ok);self.assertEqual(r.witness,())
        for bad in (replace(v,owner='wrong'),replace(v,complete=False),replace(v,edges=v.edges[:-1]),replace(v,scope_version='wrong'),replace(v,edges=(replace(v.edges[0],source='forged'),)+v.edges[1:])):
            r=self.source_call(w,bad,eb,u);self.assertFalse(r.ok);self.assertEqual(r.witness,())
        for mode in ('theorem','sorted_reference'):
            r=self.source_call(w,v,eb,u,mode);self.assertTrue(r.ok)
            for cap in range(r.work+1):
                q=self.source_call(w,v,eb,u,mode,cap)
                self.assertEqual(q.ok,cap==r.work);self.assertLessEqual(q.work,cap)
    def test_general_weighted_group_control_oracle(self):
        for n in range(6):
            ids=tuple(str(v) for v in range(n));pairs=list(combinations(ids,2))
            for em in range(1<<len(pairs)):
                es=[e for i,e in enumerate(pairs) if em>>i&1];allowed=set(es);g=CompatibilityGraph.from_edges(ids,es)
                for pattern in (1,2):
                    entries=tuple(_Entry(i,('x','r',i),str(int(i)%max(1,n//pattern))) for i in ids)
                    groups={e.id:e.source for e in entries};weights={s:int(s)+1 for s in groups.values()}
                    opt=max(sum(weights[s] for s in {groups[v] for v in vs}) for k in range(n+1) for vs in combinations(ids,k) if all(e in allowed for e in combinations(vs,2)))
                    for mode in ('group_cap','weighted_color'):
                        meter=_Meter(100000,n);ws,score,complete=_weighted_control(g,entries,weights,meter,mode)
                        self.assertTrue(complete);self.assertEqual(score,opt)
                        self.assertEqual(len(ws),len({groups[x] for x in ws}))
                        self.assertTrue(all(e in allowed for e in combinations(ws,2)))
