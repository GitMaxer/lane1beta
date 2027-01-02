import unittest,random
from itertools import combinations
from dataclasses import replace
try:
    from .cardinality_topology import *
    from .test_grouped_fact_masks import load_actual,make_universe
    from .benchmark_cardinality_topology import call,make_fixture
except ImportError:
    from cardinality_topology import *
    from cardinality_topology import _audit_cardinality_witness
    from test_grouped_fact_masks import load_actual,make_universe
    from benchmark_cardinality_topology import call,make_fixture

class TestCardinalityTopology(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h,o,r,b,e,v=load_actual();cls.h=h;cls.oracle=staticmethod(o);cls.Request=r;cls.Budget=b;cls.extract=staticmethod(e);cls.verify=staticmethod(v)
    def view(self,w,subjects=None):
        keys=tuple(f.key for f in w.facts if f.scope=='C');subjects=subjects or tuple(sorted({w.records[k].subject for k in keys}))
        req=self.Request('owner',w.version,'C',tuple(r.name for r in w.roles),1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
        eb=self.Budget(max_work_units=100000,max_edges=64,max_nodes=64,max_seeds=32,max_rows=64,max_lookups=128,max_role_checks=128)
        v=self.extract(w,req,eb,owner='owner');self.assertTrue(v.complete);return v,eb
    def run_mode(self,w,v,eb,mode='cardinality_topology',cap=10**8):return call(w,v,eb,cap,mode,self.verify)
    def brute(self,w,v):
        n=len(v.edges);p=self.oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
        allowed={frozenset(x) for x in p.compatible}
        return max(len(vs) for k in range(n+1) for vs in combinations(p.ids,k) if all(frozenset(x) in allowed for x in combinations(vs,2)))
    def test_authored_actual_exhaustive_subsets(self):
        entities,roles,facts=make_universe(self.h)
        for mask in range(1,1<<len(facts)):
            obs=tuple(x for i,x in enumerate(facts) if mask>>i&1);w=self.h.Map(entities,roles,obs);v,eb=self.view(w)
            truth=self.brute(w,v);r=self.run_mode(w,v,eb);d=self.run_mode(w,v,eb,'cardinality_direct')
            self.assertTrue(r.independently_optimal);self.assertEqual(r.cardinality,truth);self.assertEqual(d.cardinality,truth);self.assertEqual(d.witness,r.witness)
    def test_all_directed_arcs_four_subjects(self):
        h=self.h;entities={x:'T' for x in 'abcd'};roles=(h.Role('r','T','T',False),)
        all_arcs=tuple(h.Fact(f'k{i:02d}','C',a,'r',b,'one') for i,(a,b) in enumerate((a,b) for a in entities for b in entities if a!=b))
        for mask in range(1,1<<len(all_arcs)):
            obs=tuple(e for i,e in enumerate(all_arcs) if mask>>i&1);w=h.Map(entities,roles,obs);v,eb=self.view(w)
            truth=self.brute(w,v);r=self.run_mode(w,v,eb)
            self.assertTrue(r.independently_optimal);self.assertEqual(r.cardinality,truth)
    def test_fresh_actual_brute(self):
        rng=random.Random(81017)
        for i in range(72):
            n=rng.randrange(2,11);f=rng.choice(('sparse','dense','forbidden_heavy','typed_chain','mixed','duplicate_source','multi_source_proposition','subject_cycle','two_subject_asymmetric','many_subject','duplicated_functional_skew','multisource_identical'))
            w,v,eb=make_fixture(self.h,self.Request,self.Budget,self.extract,n,f,81017+i);truth=self.brute(w,v)
            for mode in MODES:
                r=self.run_mode(w,v,eb,mode);self.assertTrue(r.independently_optimal);self.assertEqual(r.cardinality,truth)
    def test_actual_multiplicity_conflict_pair_triangle_and_audit(self):
        h=self.h;entities={x:'T' for x in 'abcdefghxyz'};roles=(h.Role('f','T','T',True),h.Role('r','T','T',False),h.Role('s','T','T',False))
        # Cross-source identical proposition: all rows contribute, including
        # repeated same source. Source-local incompatible alternatives do not.
        spec=(('a1','a','f','b','one'),('a2','a','f','b','one'),('a3','a','f','b','two'),('a4','a','f','b','two'),('a5','a','f','b','three'),
              ('b1','a','f','c','one'),('b2','a','f','c','one'),('r1','a','r','x','one'),('r2','b','r','x','one'))
        facts=tuple(h.Fact(k,'C',a,p,b,s) for k,a,p,b,s in spec);w=h.Map(entities,roles,facts);v,eb=self.view(w)
        r=self.run_mode(w,v,eb);self.assertEqual(r.cardinality,5);self.assertEqual(r.witness,('a1','a2','a3','a4','a5'));self.assertEqual(r.audit.stats.winning_kind,'global_proposition')
        def audit(ids):
            if __package__:return audit_cardinality_witness(w,v,eb,ids,owner='owner',total_budget=100000)
            return _audit_cardinality_witness(w,v,eb,ids,'owner',100000,self.verify)
        a,_,_=audit(r.witness);self.assertTrue(a.ok);self.assertEqual(a.exact_upper,5)
        for ids in (('a1','a1'),('a1','b1'),('a3','r1'),('a2','a1'),('foreign',)):
            q,_,_=audit(ids);self.assertFalse(q.ok)
        # Subject functional slot picks highest multiplicity and retains all
        # repeated nonfunctional rows. Directed pair includes entire bundle.
        spec=(('f1','a','f','b','one'),('f2','a','f','b','one'),('f3','a','f','c','one'),
              ('r1','a','r','b','one'),('r2','a','r','b','one'),('r3','a','r','x','one'),
              ('q1','b','r','z','one'),('q2','b','r','z','one'),('q3','b','f','x','one'))
        w=h.Map(entities,roles,tuple(h.Fact(k,'C',a,p,b,s) for k,a,p,b,s in spec));v,eb=self.view(w)
        r=self.run_mode(w,v,eb);self.assertEqual(r.cardinality,7);self.assertEqual(r.witness,('f1','f2','q1','q2','q3','r1','r2'));self.assertEqual(r.audit.stats.winning_kind,'directed_pair')
        # Three subjects each all-to next, duplicate counts retained; 4-cycle
        # not a clique. No dedup removes cardinality.
        spec=(('a1','a','r','b','one'),('a2','a','r','b','one'),('a3','a','r','b','one'),
              ('b1','b','r','c','one'),('b2','b','r','c','one'),('c1','c','r','a','one'),('c2','c','r','a','one'),
              ('d1','d','r','e','one'),('e1','e','r','f','one'),('f1','f','r','g','one'),('g1','g','r','d','one'))
        w=h.Map(entities,roles,tuple(h.Fact(k,'C',a,p,b,s) for k,a,p,b,s in spec));v,eb=self.view(w)
        r=self.run_mode(w,v,eb);self.assertEqual(r.cardinality,7);self.assertEqual(r.witness,('a1','a2','a3','b1','b2','c1','c2'));self.assertEqual(r.audit.stats.winning_kind,'directed_triangle')
    def test_empty_ties_current_view_cutoffs(self):
        entities,roles,facts=make_universe(self.h);w=self.h.Map(entities,roles,facts);v,eb=self.view(w)
        for bad in (replace(v,owner='wrong'),replace(v,complete=False),replace(v,edges=v.edges[:-1]),replace(v,scope_version='wrong'),replace(v,edges=(replace(v.edges[0],source='forged'),)+v.edges[1:])):
            r=self.run_mode(w,bad,eb);self.assertFalse(r.ok);self.assertEqual(r.witness,())
        for mode in MODES:
            r=self.run_mode(w,v,eb,mode);self.assertTrue(r.ok)
            for cap in range(r.work+1):
                q=self.run_mode(w,v,eb,mode,cap);self.assertEqual(q.ok,cap==r.work);self.assertLessEqual(q.work,cap)
        # Scope exists, but declared seed has only closed missing slots.
        v,eb=self.view(w,subjects=('z',));self.assertEqual(v.edges,())
        r=self.run_mode(w,v,eb);self.assertTrue(r.independently_optimal);self.assertEqual(r.cardinality,0);self.assertEqual(r.witness,())
