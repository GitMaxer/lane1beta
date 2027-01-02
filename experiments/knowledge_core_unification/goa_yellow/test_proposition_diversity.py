import unittest,random
from itertools import combinations
from dataclasses import replace
try:
    from .proposition_diversity import *
    from .test_grouped_fact_masks import load_actual,make_universe
    from .benchmark_proposition_diversity import call,make_fixture
except ImportError:
    from proposition_diversity import *
    from proposition_diversity import _audit_proposition_witness
    from test_grouped_fact_masks import load_actual,make_universe
    from benchmark_proposition_diversity import call,make_fixture

class TestPropositionDiversity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h,o,r,b,e,v=load_actual();cls.h=h;cls.oracle=staticmethod(o);cls.Request=r;cls.Budget=b;cls.extract=staticmethod(e);cls.verify=staticmethod(v)
    def view(self,w,subjects=None):
        keys=tuple(f.key for f in w.facts if f.scope=='C');subjects=subjects or tuple(sorted({w.records[k].subject for k in keys}))
        req=self.Request('owner',w.version,'C',tuple(r.name for r in w.roles),1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
        eb=self.Budget(max_work_units=100000,max_edges=64,max_nodes=64,max_seeds=32,max_rows=64,max_lookups=128,max_role_checks=128)
        v=self.extract(w,req,eb,owner='owner');self.assertTrue(v.complete);return v,eb
    def run_mode(self,w,v,eb,u,mode='subject_topology',cap=10**8):return call(w,v,eb,u,cap,mode,self.verify)
    def brute(self,w,v,u):
        n=len(v.edges);p=self.oracle(w,scope='C',version=w.version,scope_version=w.scope_version if hasattr(w,'scope_version') else w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
        lookup={e.id:(e.subject,e.predicate,e.object) for e in v.edges};weights=dict(u);allowed={frozenset(x) for x in p.compatible}
        return max(sum(weights[a] for a in {lookup[x] for x in vs}) for k in range(n+1) for vs in combinations(p.ids,k)
                   if all(frozenset(x) in allowed for x in combinations(vs,2)))
    def test_authored_actual_exhaustive_subsets(self):
        entities,roles,facts=make_universe(self.h)
        for mask in range(1,1<<len(facts)):
            obs=tuple(x for i,x in enumerate(facts) if mask>>i&1);w=self.h.Map(entities,roles,obs);v,eb=self.view(w)
            u=tuple((p,(mask+i)%4) for i,p in enumerate(sorted({(e.subject,e.predicate,e.object) for e in v.edges})))
            optimum=self.brute(w,v,u);witnesses=[]
            for mode in MODES:
                r=self.run_mode(w,v,eb,u,mode)
                self.assertTrue(r.ok,(mode,mask,r));self.assertEqual(r.upper_bound,optimum);self.assertEqual(r.objective,optimum)
                if mode in ('subject_topology','direct_topology'):witnesses.append(r.witness)
            self.assertEqual(witnesses[0],witnesses[1])
    def test_fresh_actual_brute(self):
        rng=random.Random(71017)
        for i in range(60):
            n=rng.randrange(2,11);f=rng.choice(('sparse','dense','forbidden_heavy','typed_chain','mixed','duplicate_source','multi_source_proposition','subject_cycle','two_subject_asymmetric','many_subject'))
            w,v,eb,u=make_fixture(self.h,self.Request,self.Budget,self.extract,n,f,71017+i);truth=self.brute(w,v,u)
            for mode in MODES:
                r=self.run_mode(w,v,eb,u,mode);self.assertTrue(r.ok);self.assertEqual(r.objective,truth)
    def test_all_directed_arcs_four_subjects(self):
        h=self.h;entities={x:'T' for x in 'abcd'};roles=(h.Role('r','T','T',False),)
        all_arcs=tuple(h.Fact(f'k{i:02d}','C',a,'r',b,'one') for i,(a,b) in enumerate((a,b) for a in entities for b in entities if a!=b))
        for mask in range(1,1<<len(all_arcs)):
            obs=tuple(e for i,e in enumerate(all_arcs) if mask>>i&1);w=h.Map(entities,roles,obs);v,eb=self.view(w)
            u=tuple(((f.subject,f.role,f.obj),1+(i%3)) for i,f in enumerate(obs));truth=self.brute(w,v,u)
            r=self.run_mode(w,v,eb,u);self.assertTrue(r.independently_optimal);self.assertEqual(r.objective,truth)
    def test_triangle_pair_conflicts_duplicates_and_audit(self):
        h=self.h;entities={x:'T' for x in 'abcdefghxyz'};roles=(h.Role('f','T','T',True),h.Role('r','T','T',False),h.Role('s','T','T',False))
        specs=(('a1','a','r','b','one',5),('a2','a','f','b','one',8),('a3','a','f','b','one',8),
               ('b1','b','r','c','one',6),('c1','c','r','a','one',7),('a4','a','f','x','one',10),
               ('d1','d','r','e','one',4),('e1','e','r','f','one',4),('f1','f','r','g','one',4),('g1','g','r','d','one',4),
               ('multi','a','r','b','other',5),('zero','a','s','b','one',0))
        facts=tuple(h.Fact(k,'C',a,p,b,s) for k,a,p,b,s,w in specs);w=h.Map(entities,roles,facts);v,eb=self.view(w)
        u=tuple({(a,p,b):weight for k,a,p,b,s,weight in specs}.items());truth=self.brute(w,v,u)
        for mode in MODES:
            r=self.run_mode(w,v,eb,u,mode);self.assertTrue(r.ok);self.assertEqual(r.objective,truth);self.assertEqual(truth,26)
            if mode in ('subject_topology','direct_topology'):self.assertEqual(r.witness,('a1','a2','b1','c1'))
        def audit(ids,score):
            if __package__:return audit_proposition_witness(w,v,eb,u,ids,score,owner='owner',total_budget=100000)
            return _audit_proposition_witness(w,v,eb,u,ids,score,'owner',100000,self.verify)
        a,_,_=audit(('a1','a2','b1','c1'),26);self.assertTrue(a.ok);self.assertEqual(a.exact_upper,26)
        for ids,score in ((('a2','a3'),16),(('a1','multi'),10),(('a1','b1','multi'),16),(('a2','a4'),18),
                          (('d1','e1','f1','g1'),16),(('a1','zero'),5),(('a1','b1'),99),(('b1','a1'),11),(('unknown',),4)):
            q,_,_=audit(ids,score);self.assertFalse(q.ok,(ids,score,q))
        # Explicit asymmetric pair: A->B all selected; B unrestricted subject.
        facts=(h.Fact('p1','C','a','r','b','s'),h.Fact('p2','C','a','s','b','s'),h.Fact('p3','C','a','r','x','s'),
               h.Fact('p4','C','b','r','x','s'),h.Fact('p5','C','b','f','x','s'),h.Fact('p6','C','b','f','y','s'))
        w=h.Map(entities,roles,facts);v,eb=self.view(w);u=tuple(((f.subject,f.role,f.obj),i+1) for i,f in enumerate(facts))
        r=self.run_mode(w,v,eb,u);self.assertEqual(r.objective,13);self.assertEqual(r.witness,('p1','p2','p4','p6'))
    def test_zero_ties_utility_and_view_refusal(self):
        entities,roles,facts=make_universe(self.h);w=self.h.Map(entities,roles,facts);v,eb=self.view(w)
        u=tuple((p,1) for p in sorted({(e.subject,e.predicate,e.object) for e in v.edges}))
        for mode in MODES:
            z=self.run_mode(w,v,eb,tuple((p,0) for p,_ in u),mode)
            self.assertTrue(z.independently_optimal);self.assertEqual(z.witness,());self.assertEqual(z.objective,0)
        for bad in (u[:-1],u+((('foreign','r','x'),1),),u+(u[0],),((u[0][0],-1),)+u[1:],((u[0][0],True),)+u[1:],((u[0][0],1000001),)+u[1:]):
            r=self.run_mode(w,v,eb,bad);self.assertFalse(r.ok);self.assertEqual(r.witness,())
        for bad in (replace(v,owner='wrong'),replace(v,complete=False),replace(v,edges=v.edges[:-1]),replace(v,scope_version='wrong'),replace(v,edges=(replace(v.edges[0],source='forged'),)+v.edges[1:])):
            r=self.run_mode(w,bad,eb,u);self.assertFalse(r.ok);self.assertEqual(r.witness,())
        for mode in ('subject_topology','direct_topology'):
            r=self.run_mode(w,v,eb,u,mode);self.assertTrue(r.ok)
            for cap in range(r.work+1):
                q=self.run_mode(w,v,eb,u,mode,cap);self.assertEqual(q.ok,cap==r.work);self.assertLessEqual(q.work,cap)
