import unittest,random
from itertools import combinations
from dataclasses import replace
try:
    from .relaxed_quotient import *
    from .relaxed_quotient import _make_quotient,_verify_expansion,_solve_counts,_Meter,_Budget,_Refuse
    from .test_grouped_fact_masks import load_actual,make_universe
    from .operators import CompatibilityGraph
except ImportError:
    from relaxed_quotient import *
    from relaxed_quotient import _qualified_relaxed_quotient,_make_quotient,_verify_expansion,_solve_counts,_Meter,_Budget,_Refuse
    from test_grouped_fact_masks import load_actual,make_universe
    from operators import CompatibilityGraph

PARAMS=({'k':3},{'numerator':2,'denominator':3})

class TestRelaxedQuotient(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h,o,r,b,e,v=load_actual();cls.h=h;cls.oracle=staticmethod(o);cls.Request=r;cls.Budget=b;cls.extract=staticmethod(e);cls.verify=staticmethod(v)
    def view(self,w,subjects=None):
        keys=tuple(f.key for f in w.facts if f.scope=='C');subjects=subjects or tuple(sorted({w.records[k].subject for k in keys}))
        req=self.Request('owner',w.version,'C',tuple(r.name for r in w.roles),1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
        eb=self.Budget(max_work_units=1000000,max_edges=128,max_nodes=128,max_seeds=64,max_roles=128,max_rows=128,max_lookups=512,max_role_checks=512)
        v=self.extract(w,req,eb,owner='owner');self.assertTrue(v.complete);return v,eb
    def run_mode(self,w,v,eb,mode='count_pruned',cap=10**7,**param):
        if __package__:return qualified_relaxed_quotient(w,v,eb,owner='owner',total_budget=cap,mode=mode,**param)
        return _qualified_relaxed_quotient(w,v,eb,'owner',cap,param.get('k'),param.get('numerator'),param.get('denominator'),mode,self.verify)
    def brute(self,w,v,**param):
        n=len(v.edges);p=self.oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
        positive={frozenset(x) for x in p.compatible};hard={frozenset(x) for x in p.forbidden};out=set()
        for k in range(n+1):
            for vs in combinations(p.ids,k):
                pairs=tuple(frozenset(x) for x in combinations(vs,2))
                if any(x in hard for x in pairs):continue
                degrees=[sum(x in positive and a in x for x in pairs) for a in vs]
                if 'k' in param:valid=all(k-1-d<=param['k']-1 for d in degrees)
                else:valid=all(param['denominator']*d>=param['numerator']*(k-1) for d in degrees)
                if valid:out.add(vs)
        return out
    def test_authored_actual_exhaustive_subsets(self):
        entities,roles,facts=make_universe(self.h)
        for mask in range(1,1<<len(facts)):
            obs=tuple(x for i,x in enumerate(facts) if mask>>i&1);w=self.h.Map(entities,roles,obs);v,eb=self.view(w)
            for param in PARAMS:
                truth=self.brute(w,v,**param);opt=max(map(len,truth))
                for mode in MODES:
                    r=self.run_mode(w,v,eb,mode,**param)
                    self.assertTrue(r.ok,(mask,param,mode,r));self.assertTrue(r.solve.search.complete)
                    self.assertEqual(len(r.solve.search.witness),opt);self.assertIn(r.solve.search.witness,truth)
                    self.assertEqual(r.solve.search.epistemic_kind,'hypothesis')
    def test_fresh_actual_duplicates_random(self):
        h=self.h;rng=random.Random(101107);entities={x:'T' for x in 'abcde'};roles=(h.Role('f','T','T',True),h.Role('r','T','T',False))
        for i in range(72):
            n=rng.randrange(1,11);obs=[]
            for j in range(n):
                if j and rng.random()<.4:e=replace(rng.choice(obs),key=f'k{j:02d}')
                else:e=h.Fact(f'k{j:02d}','C',rng.choice(tuple(entities)),rng.choice(roles).name,rng.choice(tuple(entities)),f's{rng.randrange(3)}')
                obs.append(e)
            w=h.Map(entities,roles,tuple(obs));v,eb=self.view(w)
            for param in PARAMS:
                truth=self.brute(w,v,**param);opt=max(map(len,truth))
                for mode in MODES:
                    r=self.run_mode(w,v,eb,mode,**param);self.assertTrue(r.ok);self.assertEqual(len(r.solve.search.witness),opt)
    def test_partial_counts_and_hard_conflict(self):
        h=self.h;entities={x:'T' for x in 'abcd'};roles=(h.Role('r','T','T',False),)
        for bridge,param,expected in ((1,{'k':3},5),(4,{'numerator':2,'denominator':3},8)):
            facts=tuple(h.Fact(f'a{i}','C','a','r','b','s') for i in range(3))+tuple(h.Fact(f'b{i}','C','c','r','d','s') for i in range(2))+tuple(h.Fact(f'c{i}','C','b','r','c','s') for i in range(bridge))
            w=h.Map(entities,roles,facts);v,eb=self.view(w);truth=self.brute(w,v,**param);self.assertEqual(max(map(len,truth)),expected)
            for mode in MODES:
                r=self.run_mode(w,v,eb,mode,**param);self.assertTrue(r.ok);self.assertEqual(len(r.solve.search.witness),expected);self.assertEqual(r.solve.counts,(2,2,bridge))
                self.assertEqual(len(r.solve.search.missing_pairs),4)
        roles=(h.Role('f','T','T',True),)
        facts=tuple(h.Fact(f'a{i}','C','a','f','b','s') for i in range(3))+tuple(h.Fact(f'b{i}','C','a','f','c','s') for i in range(2))
        w=h.Map(entities,roles,facts);v,eb=self.view(w)
        for param in PARAMS:
            r=self.run_mode(w,v,eb,**param);self.assertTrue(r.ok);self.assertEqual(len(r.solve.search.witness),3);self.assertEqual(r.solve.search.missing_pairs,())
    def test_detached_arbitrary_true_twin_partition_and_tamper(self):
        ids=('a','b','c','d','e','f');g=CompatibilityGraph.from_edges(ids,(('a','b'),('c','d'),('e','f'),('a','e'),('a','f'),('b','e'),('b','f'),('c','e'),('c','f'),('d','e'),('d','f')))
        groups=((0,1),(2,3),(4,5))
        q,p,s=solve_verified_true_twins(g,groups,budget=100000,k=3);self.assertTrue(p.ok and s.ok)
        for bad in (replace(q,rows=(0,)*q.size),replace(q,forbidden=(1,)*q.size),replace(q,masks=(0,)*q.size),replace(q,groups=((0,2),(1,3),(4,5)))):
            self.assertFalse(verify_quotient_graph(g,bad,budget=100000).ok)
        for bad in (((0,2),(1,3),(4,5)),((0,1),(2,3)),((0,1),(1,2),(3,4,5))):
            a,p,s=solve_verified_true_twins(g,bad,budget=100000,k=3);self.assertFalse(p.ok);self.assertIsNone(s)
    def test_cutoffs_stale_and_empty(self):
        entities,roles,facts=make_universe(self.h);w=self.h.Map(entities,roles,facts);v,eb=self.view(w)
        for param in PARAMS:
            r=self.run_mode(w,v,eb,**param);truth=self.brute(w,v,**param)
            self.assertTrue(r.ok)
            for cap in range(0,r.work+1,max(1,r.work//64)):
                q=self.run_mode(w,v,eb,cap=cap,**param);self.assertLessEqual(q.work,cap)
                if q.ok:self.assertIn(q.solve.search.witness,truth)
            for bad in (replace(v,owner='wrong'),replace(v,complete=False),replace(v,edges=v.edges[:-1]),replace(v,scope_version='wrong')):
                q=self.run_mode(w,bad,eb,**param);self.assertFalse(q.ok)
        v,eb=self.view(w,subjects=('z',));r=self.run_mode(w,v,eb,k=3);self.assertTrue(r.ok);self.assertEqual(r.solve.search.witness,());self.assertTrue(r.solve.search.complete)
    def test_detached_exhaustive_small_graph_singletons(self):
        # General true-twin quotient count model reduces to ordinary vertices;
        # no HKB assumption required in this structural oracle seam.
        for n in range(5):
            ids=tuple(str(v) for v in range(n));pairs=list(combinations(ids,2))
            for em in range(1<<len(pairs)):
                es=[e for i,e in enumerate(pairs) if em>>i&1];g=CompatibilityGraph.from_edges(ids,es);allowed=set(es)
                for param in PARAMS:
                    def valid(vs):
                        d=[sum((min(a,b),max(a,b)) in allowed for b in vs if a!=b) for a in vs]
                        return all(len(vs)-1-x<=2 for x in d) if 'k' in param else all(3*x>=2*(len(vs)-1) for x in d)
                    opt=max(len(vs) for k in range(n+1) for vs in combinations(ids,k) if valid(vs))
                    for mode in MODES:
                        q,p,s=solve_verified_true_twins(g,tuple((i,) for i in range(n)),budget=100000,mode=mode,**param)
                        self.assertTrue(p.ok and s.ok);self.assertTrue(s.search.complete);self.assertEqual(len(s.search.witness),opt)

    def test_expanded_true_twins_all_ternary_three_group_models(self):
        # Independent actual-subset oracle on every ternary 3-group relation
        # and all multiplicities 1..3; tests nontrivial integer count pruning.
        from itertools import product
        if __package__:
            from .relaxed_quotient import _count_audit
        else:
            from relaxed_quotient import _count_audit
        for counts in product(range(1,4),repeat=3):
            n=sum(counts);ids=tuple(f'v{i:02d}' for i in range(n));groups=[];start=0
            for c in counts:groups.append(tuple(range(start,start+c)));start+=c
            for state in product(range(3),repeat=3):
                pos=[];hard=[]
                for group in groups:pos.extend((ids[a],ids[b]) for a,b in combinations(group,2))
                for (i,j),kind in zip(combinations(range(3),2),state):
                    if kind:
                        target=pos if kind==1 else hard
                        target.extend((ids[a],ids[b]) for a in groups[i] for b in groups[j])
                g=CompatibilityGraph.from_edges(ids,pos,hard);yes={frozenset(x) for x in pos};no={frozenset(x) for x in hard}
                for param in PARAMS:
                    def valid(vs):
                        pairs=tuple(frozenset(p) for p in combinations(vs,2))
                        if any(p in no for p in pairs):return False
                        deg=[sum(p in yes and v in p for p in pairs) for v in vs]
                        return all(len(vs)-1-d<=2 for d in deg) if 'k' in param else all(3*d>=2*(len(vs)-1) for d in deg)
                    optimum=max(len(vs) for k in range(n+1) for vs in combinations(ids,k) if valid(vs))
                    for mode in MODES:
                        q,p,s=solve_verified_true_twins(g,tuple(groups),budget=100000,mode=mode,**param)
                        self.assertTrue(p.ok and s.ok);self.assertTrue(s.search.complete);self.assertEqual(len(s.search.witness),optimum)
                        self.assertTrue(valid(s.search.witness))
                        altered=tuple((c+1)%(len(gr)+1) if i==0 else c for i,(c,gr) in enumerate(zip(s.counts,groups)))
                        with self.assertRaises(_Refuse):_count_audit(g,q,altered,s.search.witness,100000)
