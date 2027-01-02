import unittest,random
from itertools import combinations,product
from dataclasses import replace
try:
    from .kplex_support import *
    from .kplex_support import _support_info,_counts_from_info,_Meter
    from .quotient_runs import build_run_quotient
    from .test_grouped_fact_masks import load_actual,make_universe
    from .operators import CompatibilityGraph
except ImportError:
    from kplex_support import *
    from kplex_support import _qualified_k3_support,_support_info,_counts_from_info,_Meter
    from quotient_runs import build_run_quotient
    from test_grouped_fact_masks import load_actual,make_universe
    from operators import CompatibilityGraph

class TestKplexSupport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h,o,r,b,e,v=load_actual();cls.h=h;cls.oracle=staticmethod(o);cls.Request=r;cls.Budget=b;cls.extract=staticmethod(e);cls.verify=staticmethod(v)
    def view(self,w,subjects=None):
        keys=tuple(f.key for f in w.facts if f.scope=='C');subjects=subjects or tuple(sorted({w.records[k].subject for k in keys}))
        req=self.Request('owner',w.version,'C',tuple(r.name for r in w.roles),1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
        eb=self.Budget(max_work_units=1000000,max_edges=128,max_nodes=128,max_seeds=64,max_roles=128,max_rows=128,max_lookups=512,max_role_checks=512)
        v=self.extract(w,req,eb,owner='owner');self.assertTrue(v.complete);return v,eb
    def run_mode(self,w,v,eb,mode='support_pruned',cap=10**7):
        if __package__:return qualified_k3_support(w,v,eb,owner='owner',total_budget=cap,mode=mode)
        return _qualified_k3_support(w,v,eb,'owner',cap,mode,self.verify)
    def brute(self,w,v):
        n=len(v.edges);p=self.oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
        positive={frozenset(x) for x in p.compatible};hard={frozenset(x) for x in p.forbidden};out=set()
        for k in range(n+1):
            for vs in combinations(p.ids,k):
                pairs=tuple(frozenset(x) for x in combinations(vs,2))
                if any(x in hard for x in pairs):continue
                degrees=[sum(x in positive and a in x for x in pairs) for a in vs]
                if all(k-1-x<=2 for x in degrees):out.add(vs)
        return out
    def test_authored_actual_oracle(self):
        entities,roles,facts=make_universe(self.h)
        for mask in range(1,1<<len(facts)):
            obs=tuple(x for i,x in enumerate(facts) if mask>>i&1);w=self.h.Map(entities,roles,obs);v,eb=self.view(w);truth=self.brute(w,v);opt=max(map(len,truth))
            for mode in MODES:
                r=self.run_mode(w,v,eb,mode);self.assertTrue(r.ok,(mask,mode,r));self.assertTrue(r.search.complete);self.assertEqual(len(r.search.witness),opt);self.assertIn(r.search.witness,truth)
    def test_random_actual_duplicates(self):
        h=self.h;rng=random.Random(103117);entities={x:'T' for x in 'abcde'};roles=(h.Role('f','T','T',True),h.Role('r','T','T',False))
        for i in range(72):
            n=rng.randrange(1,11);obs=[]
            for j in range(n):
                if j and rng.random()<.45:e=replace(rng.choice(obs),key=f'k{j:02d}')
                else:e=h.Fact(f'k{j:02d}','C',rng.choice(tuple(entities)),rng.choice(roles).name,rng.choice(tuple(entities)),f's{rng.randrange(3)}')
                obs.append(e)
            w=h.Map(entities,roles,tuple(obs));v,eb=self.view(w);truth=self.brute(w,v)
            for mode in MODES:
                r=self.run_mode(w,v,eb,mode);self.assertTrue(r.ok);self.assertEqual(len(r.search.witness),max(map(len,truth)))
    def test_all_ternary_three_group_fixed_support_counts(self):
        for mult in product(range(1,4),repeat=3):
            n=sum(mult);ids=tuple(f'v{i:02d}' for i in range(n));groups=[];start=0
            for c in mult:groups.append(tuple(range(start,start+c)));start+=c
            for state in product(range(3),repeat=3):
                pos=[];hard=[];pairs=tuple(combinations(range(3),2));rel=dict(zip(pairs,state))
                for g in groups:pos.extend((ids[a],ids[b]) for a,b in combinations(g,2))
                for (i,j),kind in rel.items():
                    if kind:(pos if kind==1 else hard).extend((ids[a],ids[b]) for a in groups[i] for b in groups[j])
                g=CompatibilityGraph.from_edges(ids,pos,hard);q,p=build_run_quotient(g,tuple(groups),budget=100000);self.assertTrue(p.ok)
                nonadj=tuple(7&~q.rows[i]&~(1<<i) for i in range(3));globalopt=0
                for r in range(8):
                    options=[range(1,m+1) if r>>i&1 else (0,) for i,m in enumerate(mult)]
                    feasible=[]
                    for x in product(*options):
                        valid=True
                        for i,c in enumerate(x):
                            if not c:continue
                            if any(x[j] and rel[min(i,j),max(i,j)]==2 for j in range(3) if j!=i):valid=False;break
                            if sum(x[j] for j in range(3) if j!=i and rel[min(i,j),max(i,j)]!=1)>2:valid=False;break
                        if valid:feasible.append(x)
                    m=_Meter(100000,3);info=_support_info(q,mult,nonadj,r,m)
                    if not feasible:self.assertIsNone(info)
                    else:
                        x=_counts_from_info(q,mult,r,info,m);self.assertIn(x,feasible);self.assertEqual(sum(x),max(map(sum,feasible)));globalopt=max(globalopt,sum(x))
                for mode in MODES:
                    q2,p2,s=solve_support_true_twins(g,tuple(groups),budget=100000,mode=mode);self.assertTrue(p2.ok and s.ok);self.assertTrue(s.search.complete);self.assertEqual(len(s.search.witness),globalopt)
    def test_random_four_group_and_nonmaximal_support(self):
        rng=random.Random(103119)
        for _ in range(120):
            mult=[rng.randrange(1,4) for i in range(4)];n=sum(mult);ids=tuple(f'v{i:02d}' for i in range(n));groups=[];start=0;pos=[];hard=[]
            for c in mult:
                group=tuple(range(start,start+c));groups.append(group);start+=c;pos.extend((ids[a],ids[b]) for a,b in combinations(group,2))
            rel={}
            for i,j in combinations(range(4),2):
                k=rng.randrange(3);rel[i,j]=k
                if k:(pos if k==1 else hard).extend((ids[a],ids[b]) for a in groups[i] for b in groups[j])
            g=CompatibilityGraph.from_edges(ids,pos,hard)
            optimum=0
            for x in product(*(range(c+1) for c in mult)):
                if any(x[i] and x[j] and k==2 for (i,j),k in rel.items()):continue
                if all(not x[i] or sum(x[j] for j in range(4) if j!=i and rel[min(i,j),max(i,j)]!=1)<=2 for i in range(4)):optimum=max(optimum,sum(x))
            for mode in MODES:
                q,p,s=solve_support_true_twins(g,tuple(groups),budget=100000,mode=mode);self.assertTrue(p.ok and s.ok);self.assertEqual(len(s.search.witness),optimum)
        # Maximal support {A,B} is worse than nonmaximal {A}: A universal
        # multiplicity5 drops to2 when unknown B selected.
        ids=tuple(str(i) for i in range(6));g=CompatibilityGraph.from_edges(ids,tuple(combinations(ids[:5],2)))
        q,p,s=solve_support_true_twins(g,((0,1,2,3,4),(5,)),budget=100000);self.assertTrue(s.ok);self.assertEqual(s.counts,(5,0))
        q,p,s=solve_support_true_twins(g,((0,5),(1,2,3,4)),budget=100000);self.assertFalse(p.ok)
    def test_partial_bridge_cutoffs_and_tamper(self):
        h=self.h;entities={x:'T' for x in 'abcd'};roles=(h.Role('r','T','T',False),)
        facts=tuple(h.Fact(f'a{i}','C','a','r','b','s') for i in range(3))+tuple(h.Fact(f'b{i}','C','c','r','d','s') for i in range(2))+(h.Fact('c0','C','b','r','c','s'),)
        w=h.Map(entities,roles,facts);v,eb=self.view(w);truth=self.brute(w,v)
        for mode in MODES:
            r=self.run_mode(w,v,eb,mode);self.assertTrue(r.ok);self.assertEqual(r.count_solve.counts,(2,2,1));self.assertEqual(len(r.search.witness),5)
            for cap in range(0,r.work+1,max(1,r.work//64)):
                q=self.run_mode(w,v,eb,mode,cap);self.assertLessEqual(q.work,cap)
                if q.ok:self.assertIn(q.search.witness,truth)
        for bad in (replace(v,owner='wrong'),replace(v,complete=False),replace(v,edges=v.edges[:-1]),replace(v,scope_version='wrong')):
            self.assertFalse(self.run_mode(w,bad,eb).ok)
        with self.assertRaises(TypeError):qualified_k3_support(w,v,eb,owner='owner',total_budget=100000,numerator=2,denominator=3)
