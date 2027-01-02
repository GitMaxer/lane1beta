import unittest,random
from itertools import combinations
from dataclasses import replace
try:
    from .maximal_topology import *
    from .test_grouped_fact_masks import load_actual,make_universe
    from .operators import CompatibilityGraph
except ImportError:
    from maximal_topology import *
    from maximal_topology import _maximal_witnesses,_audit_maximal_compatibility,_audit_rows,_canonical,_Ledger
    from proposition_diversity import _actual_entries
    from test_grouped_fact_masks import load_actual,make_universe
    from operators import CompatibilityGraph

class TestMaximalTopology(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h,o,r,b,e,v=load_actual();cls.h=h;cls.oracle=staticmethod(o);cls.Request=r;cls.Budget=b;cls.extract=staticmethod(e);cls.verify=staticmethod(v)
    def view(self,w,subjects=None):
        keys=tuple(f.key for f in w.facts if f.scope=='C');subjects=subjects or tuple(sorted({w.records[k].subject for k in keys}))
        req=self.Request('owner',w.version,'C',tuple(r.name for r in w.roles),1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
        eb=self.Budget(max_work_units=1000000,max_edges=128,max_nodes=128,max_seeds=64,max_roles=128,max_rows=128,max_lookups=512,max_role_checks=512)
        v=self.extract(w,req,eb,owner='owner');self.assertTrue(v.complete);return v,eb
    def run_mode(self,w,v,eb,mode='hash_topology',cap=10**7,limit=4096):
        if __package__:return maximal_compatibility_witnesses(w,v,eb,owner='owner',total_budget=cap,mode=mode,output_limit=limit)
        return _maximal_witnesses(w,v,eb,'owner',cap,limit,mode,self.verify)
    def brute(self,w,v):
        n=len(v.edges);p=self.oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
        allowed={frozenset(x) for x in p.compatible};out=set();ids=p.ids
        for k in range(n+1):
            for vs in combinations(ids,k):
                if all(frozenset(x) in allowed for x in combinations(vs,2)) and not any(all(frozenset((a,b)) in allowed for b in vs) for a in ids if a not in vs):out.add(vs)
        return out,p
    def test_authored_actual_exhaustive_subsets(self):
        entities,roles,facts=make_universe(self.h)
        for mask in range(1,1<<len(facts)):
            obs=tuple(x for i,x in enumerate(facts) if mask>>i&1);w=self.h.Map(entities,roles,obs);v,eb=self.view(w)
            truth,p=self.brute(w,v);r=self.run_mode(w,v,eb);d=self.run_mode(w,v,eb,'sorted_topology')
            self.assertTrue(r.complete,(mask,r));self.assertTrue(d.complete);self.assertEqual(set(r.witnesses),truth);self.assertEqual(d.witnesses,r.witnesses)
            # Exact independently sorted current audit rows vs actual pair
            # classifier across every authored adversarial subset.
            if not __package__:
                m=_Ledger(100000,len(v.edges)).channel('x');actual,_=_actual_entries(w,v,m);es,ids=_canonical(actual,m)
                self.assertEqual(ids,p.ids);self.assertEqual(_audit_rows(es,m),CompatibilityGraph.from_edges(p.ids,p.compatible,p.forbidden).rows)
    def test_all_directed_arcs_four_subjects(self):
        h=self.h;entities={x:'T' for x in 'abcd'};roles=(h.Role('r','T','T',False),)
        all_arcs=tuple(h.Fact(f'k{i:02d}','C',a,'r',b,'one') for i,(a,b) in enumerate((a,b) for a in entities for b in entities if a!=b))
        for mask in range(1,1<<len(all_arcs)):
            obs=tuple(e for i,e in enumerate(all_arcs) if mask>>i&1);w=h.Map(entities,roles,obs);v,eb=self.view(w)
            truth,_=self.brute(w,v);r=self.run_mode(w,v,eb)
            self.assertTrue(r.complete,(mask,r));self.assertEqual(set(r.witnesses),truth)
    def test_fresh_actual_brute(self):
        rng=random.Random(91017);h=self.h;entities={x:'T' for x in 'abcde'};roles=(h.Role('r','T','T',False),h.Role('f','T','T',True),h.Role('g','T','T',True))
        for i in range(72):
            n=rng.randrange(1,11);obs=[]
            for j in range(n):
                if j and rng.random()<.25:a=replace(rng.choice(obs),key=f'k{j:02d}')
                else:a=h.Fact(f'k{j:02d}','C',rng.choice(tuple(entities)),rng.choice(roles).name,rng.choice(tuple(entities)),f's{rng.randrange(3)}')
                obs.append(a)
            w=h.Map(entities,roles,tuple(obs));v,eb=self.view(w);truth,_=self.brute(w,v)
            for mode in MODES:
                r=self.run_mode(w,v,eb,mode);self.assertTrue(r.complete);self.assertEqual(set(r.witnesses),truth)
    def test_exponential_output_limit_and_exact_boundary(self):
        h=self.h;entities={'x':'T','y':'T','z':'T','unused':'T'}
        def fixture(k):
            roles=tuple(h.Role(f'f{i}','T','T',True) for i in range(k));obs=tuple(h.Fact(f'r{i:02d}{b}','C','x',role.name,b,'same') for i,role in enumerate(roles) for b in ('y','z'))
            w=h.Map(entities,roles,obs);v,eb=self.view(w);return w,v,eb
        w,v,eb=fixture(2)
        for mode in MODES:
            a=self.run_mode(w,v,eb,mode,limit=3);self.assertEqual(a.status,'output_limit');self.assertFalse(a.complete);self.assertEqual(len(a.witnesses),3);self.assertTrue(a.locally_verified)
            q=self.run_mode(w,v,eb,mode,limit=4);self.assertTrue(q.complete);self.assertEqual(len(q.witnesses),4)
            q2=self.run_mode(w,v,eb,mode,limit=5);self.assertTrue(q2.complete);self.assertEqual(q.witnesses,q2.witnesses)
            under=self.run_mode(w,v,eb,mode,cap=q.work-1,limit=4);self.assertFalse(under.complete);self.assertTrue(under.production_complete);self.assertTrue(under.locally_verified);self.assertEqual(under.witnesses,q.witnesses)
            for cap in range(q.work+1):
                r=self.run_mode(w,v,eb,mode,cap,4);self.assertLessEqual(r.work,cap);self.assertEqual(r.complete,cap==q.work)
                self.assertLessEqual(len(r.witnesses),4)
        w,v,eb=fixture(32);q=self.run_mode(w,v,eb,limit=8,cap=1000000)
        self.assertEqual(q.status,'output_limit');self.assertEqual(len(q.witnesses),8);self.assertTrue(q.locally_verified);self.assertFalse(q.complete)
    def test_current_view_and_independent_audit_tamper_empty(self):
        entities,roles,facts=make_universe(self.h);w=self.h.Map(entities,roles,facts);v,eb=self.view(w);r=self.run_mode(w,v,eb)
        self.assertTrue(r.complete)
        def audit(ws,complete):
            if __package__:return audit_maximal_compatibility(w,v,eb,ws,owner='owner',total_budget=100000,claim_complete=complete)
            return _audit_maximal_compatibility(w,v,eb,ws,'owner',100000,complete,self.verify)
        a,_,_=audit(r.witnesses,True);self.assertTrue(a.ok and a.complete)
        for bad,complete in ((r.witnesses[:-1],True),(r.witnesses+(r.witnesses[0],),False),((('a','c'),),False),((('a',),),False),((('a','a'),),False),((('foreign',),),False)):
            q,_,_=audit(bad,complete);self.assertFalse(q.ok,(bad,complete,q))
        for bad in (replace(v,owner='wrong'),replace(v,complete=False),replace(v,edges=v.edges[:-1]),replace(v,scope_version='wrong'),replace(v,edges=(replace(v.edges[0],source='forged'),)+v.edges[1:])):
            q=self.run_mode(w,bad,eb);self.assertEqual(q.status,'refused');self.assertEqual(q.witnesses,())
        v,eb=self.view(w,subjects=('z',));self.assertEqual(v.edges,())
        q=self.run_mode(w,v,eb);self.assertTrue(q.complete);self.assertEqual(q.witnesses,((),))
