import unittest,random
from itertools import combinations,product,permutations
from dataclasses import replace
try:
    from .kplex_support_delta import *
    from .kplex_support_delta import _State,_Meter,_Budget
    from .quotient_runs import build_run_quotient
    from .test_grouped_fact_masks import load_actual,make_universe
    from .operators import CompatibilityGraph
except ImportError:
    from kplex_support_delta import *
    from kplex_support_delta import _State,_Meter,_Budget,_qualified_delta
    from quotient_runs import build_run_quotient
    from test_grouped_fact_masks import load_actual,make_universe
    from operators import CompatibilityGraph

def snapshot(state):
    return (state.r,state.sat,state.nonuniv,state.eligible,state.score,state.gap,tuple(state.degrees),tuple(state.counts))

def expanded(mult,relations):
    n=sum(mult);ids=tuple(f'v{i:03d}' for i in range(n));groups=[];start=0;pos=[];hard=[]
    for c in mult:
        g=tuple(range(start,start+c));groups.append(g);start+=c;pos.extend((ids[a],ids[b]) for a,b in combinations(g,2))
    for (i,j),k in relations.items():
        if k:(pos if k==1 else hard).extend((ids[a],ids[b]) for a in groups[i] for b in groups[j])
    g=CompatibilityGraph.from_edges(ids,pos,hard);q,p=build_run_quotient(g,tuple(groups),budget=1000000)
    assert p.ok
    return g,q,tuple(groups)

def oracle_state(mult,relations,r):
    n=len(mult);selected=[i for i in range(n) if r>>i&1]
    if any(relations[min(i,j),max(i,j)]==2 for i,j in combinations(selected,2)):return None
    d=[sum(j!=i and relations[min(i,j),max(i,j)]!=1 for j in selected) if i in selected else 0 for i in range(n)]
    if max(d,default=0)>2:return None
    # Independent exhaustive integer count oracle for this fixed support.
    valid=[]
    for x in product(*(range(1,m+1) if r>>i&1 else (0,) for i,m in enumerate(mult))):
        if all(not x[i] or sum(x[j] for j in selected if j!=i and relations[min(i,j),max(i,j)]!=1)<=2 for i in range(n)):valid.append(x)
    best=max(map(sum,valid));return d,set(x for x in valid if sum(x)==best)


class TestKplexSupportDelta(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h,o,r,b,e,v=load_actual();cls.h=h;cls.oracle=staticmethod(o);cls.Request=r;cls.Budget=b;cls.extract=staticmethod(e);cls.verify=staticmethod(v)
    def view(self,w,subjects=None):
        keys=tuple(f.key for f in w.facts if f.scope=='C');subjects=subjects or tuple(sorted({w.records[k].subject for k in keys}))
        req=self.Request('owner',w.version,'C',tuple(r.name for r in w.roles),1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
        eb=self.Budget(max_work_units=1000000,max_edges=128,max_nodes=128,max_seeds=64,max_roles=128,max_rows=128,max_lookups=512,max_role_checks=512)
        v=self.extract(w,req,eb,owner='owner');self.assertTrue(v.complete);return v,eb
    def run_mode(self,w,v,eb,mode='delta_pruned',cap=10**7):
        if __package__:return qualified_k3_support_delta(w,v,eb,owner='owner',total_budget=cap,mode=mode)
        return _qualified_delta(w,v,eb,'owner',cap,mode,self.verify)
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
    def verify_state(self,state,mult,rel):
        d,valid=oracle_state(mult,rel,state.r)
        self.assertEqual(tuple(state.degrees),tuple(d));self.assertIn(tuple(state.counts),valid)
        self.assertEqual(state.score,sum(state.counts));self.assertEqual(state.sat,sum(1<<i for i,v in enumerate(d) if v==2))
        self.assertEqual(state.nonuniv,sum(1<<i for i,v in enumerate(d) if v>0))
        self.assertEqual(state.eligible,sum(1<<i for i,v in enumerate(d) if v>0 and state.counts[i]==2))
        self.assertEqual(state.gap,sum(state.counts[i]*state.counts[j] for (i,j),k in rel.items() if k!=1))
    def test_all_ternary_three_group_insertion_orders_and_solver(self):
        for mult in product(range(1,4),repeat=3):
            for values in product(range(3),repeat=3):
                rel=dict(zip(combinations(range(3),2),values));g,q,groups=expanded(mult,rel)
                globalopt=0
                for r in range(8):
                    truth=oracle_state(mult,rel,r)
                    if truth is not None:globalopt=max(globalopt,max(map(sum,truth[1])))
                for order in permutations(range(3)):
                    m=_Meter(100000,3);state=_State(q,m);stack=[]
                    for v in order:
                        before=snapshot(state);truth=oracle_state(mult,rel,state.r|(1<<v));delta=state.advance(v,m)
                        if truth is None:self.assertIsNone(delta);self.assertEqual(snapshot(state),before);continue
                        self.assertIsNotNone(delta);self.verify_state(state,mult,rel);stack.append((delta,before))
                    for delta,before in reversed(stack):state.undo(delta);self.assertEqual(snapshot(state),before)
                    self.assertEqual(state.steps,state.rollbacks);self.assertLessEqual(state.max_touched,7)
                for mode in MODES:
                    _,p,s,stats=solve_delta_true_twins(g,groups,budget=100000,mode=mode)
                    self.assertTrue(p.ok and s.ok);self.assertTrue(s.search.complete);self.assertEqual(len(s.search.witness),globalopt);self.assertEqual(stats.steps,stats.rollbacks)
    def test_random_larger_state_and_transaction_cutoffs(self):
        rng=random.Random(104119)
        for t in (4,5,6):
            for _ in range(40):
                mult=tuple(rng.randrange(1,4) for i in range(t));rel={p:rng.randrange(3) for p in combinations(range(t),2)};g,q,groups=expanded(mult,rel)
                for _ in range(4):
                    order=list(range(t));rng.shuffle(order);m=_Meter(100000,t);state=_State(q,m);stack=[]
                    for v in order:
                        before=snapshot(state);truth=oracle_state(mult,rel,state.r|(1<<v));delta=state.advance(v,m)
                        if truth is None:self.assertIsNone(delta);self.assertEqual(snapshot(state),before);continue
                        self.verify_state(state,mult,rel);stack.append((delta,before))
                    for delta,before in reversed(stack):state.undo(delta);self.assertEqual(snapshot(state),before)
                optimum=max(max(map(sum,x[1])) for r in range(1<<t) if (x:=oracle_state(mult,rel,r)) is not None)
                _,p,s,stats=solve_delta_true_twins(g,groups,budget=100000,mode='delta_pruned');self.assertTrue(p.ok and s.ok);self.assertTrue(s.search.complete);self.assertEqual(len(s.search.witness),optimum)
        # Complement path: adding center/endpoint can lose old universal counts.
        mult=(5,4,3,2);rel={(0,1):0,(0,2):1,(0,3):1,(1,2):0,(1,3):1,(2,3):0};_,q,_=expanded(mult,rel)
        m=_Meter(100000,4);state=_State(q,m);d0=state.advance(0,m);d1=state.advance(1,m);before=snapshot(state)
        meter=_Meter(100000,4);d2=state.advance(2,meter);needed=meter.work;self.verify_state(state,mult,rel);state.undo(d2);self.assertEqual(snapshot(state),before)
        for cap in range(needed+1):
            meter=_Meter(cap,4)
            try:d=state.advance(2,meter)
            except _Budget:self.assertEqual(snapshot(state),before);continue
            self.assertIsNotNone(d);self.assertEqual(cap,needed);meter.budget=meter.work;state.undo(d);self.assertEqual(snapshot(state),before)
        state.undo(d1);state.undo(d0);self.assertEqual(state.steps,state.rollbacks)
    def test_actual_authored_oracle(self):
        entities,roles,facts=make_universe(self.h)
        for mask in range(1,1<<len(facts)):
            obs=tuple(x for i,x in enumerate(facts) if mask>>i&1);w=self.h.Map(entities,roles,obs);v,eb=self.view(w);truth=self.brute(w,v)
            for mode in MODES:
                r=self.run_mode(w,v,eb,mode);self.assertTrue(r.ok,(mask,mode,r));self.assertTrue(r.search.complete)
                self.assertEqual(len(r.search.witness),max(map(len,truth)));self.assertIn(r.search.witness,truth)
                self.assertEqual(r.delta.steps,r.delta.rollbacks);self.assertLessEqual(r.delta.max_touched,7)
    def test_actual_random_and_partial_nonmaximal_cutoff(self):
        h=self.h;rng=random.Random(104117);entities={x:'T' for x in 'abcde'};roles=(h.Role('f','T','T',True),h.Role('r','T','T',False))
        for i in range(72):
            n=rng.randrange(1,11);obs=[]
            for j in range(n):
                if j and rng.random()<.45:e=replace(rng.choice(obs),key=f'k{j:02d}')
                else:e=h.Fact(f'k{j:02d}','C',rng.choice(tuple(entities)),rng.choice(roles).name,rng.choice(tuple(entities)),f's{rng.randrange(3)}')
                obs.append(e)
            w=h.Map(entities,roles,tuple(obs));v,eb=self.view(w);truth=self.brute(w,v)
            for mode in MODES:
                r=self.run_mode(w,v,eb,mode);self.assertTrue(r.ok);self.assertEqual(len(r.search.witness),max(map(len,truth)));self.assertEqual(r.delta.steps,r.delta.rollbacks)
        entities={x:'T' for x in 'abcd'};roles=(h.Role('r','T','T',False),)
        facts=tuple(h.Fact(f'a{i}','C','a','r','b','s') for i in range(3))+tuple(h.Fact(f'b{i}','C','c','r','d','s') for i in range(2))+(h.Fact('c0','C','b','r','c','s'),)
        w=h.Map(entities,roles,facts);v,eb=self.view(w);truth=self.brute(w,v)
        for mode in MODES:
            r=self.run_mode(w,v,eb,mode);self.assertTrue(r.ok);self.assertEqual(r.result.count_solve.counts,(2,2,1))
            for cap in range(0,r.work+1,max(1,r.work//64)):
                z=self.run_mode(w,v,eb,mode,cap);self.assertLessEqual(z.work,cap);self.assertEqual(z.delta.steps,z.delta.rollbacks)
                if z.ok:self.assertIn(z.search.witness,truth)
        g,q,groups=expanded((5,1),{(0,1):0});_,p,s,stats=solve_delta_true_twins(g,groups,budget=100000);self.assertTrue(s.ok);self.assertEqual(s.counts,(5,0))
        for bad in (replace(v,owner='wrong'),replace(v,complete=False),replace(v,edges=v.edges[:-1]),replace(v,scope_version='wrong')):
            self.assertFalse(self.run_mode(w,bad,eb).ok)
