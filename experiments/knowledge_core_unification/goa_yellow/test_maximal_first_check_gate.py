import unittest
from itertools import combinations
from dataclasses import replace
try:
    from .maximal_first_check_gate import *
    from .maximal_topology import maximal_compatibility_witnesses
    from .test_grouped_fact_masks import load_actual,make_universe
except ImportError:
    from maximal_first_check_gate import *
    from maximal_first_check_gate import _guarded_witnesses
    from maximal_topology import _maximal_witnesses
    from test_grouped_fact_masks import load_actual,make_universe

class TestMaximalFirstCheckGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h,o,r,b,e,v=load_actual();cls.h=h;cls.oracle=staticmethod(o);cls.Request=r;cls.Budget=b;cls.extract=staticmethod(e);cls.verify=staticmethod(v)
    def view(self,w,subjects=None):
        keys=tuple(f.key for f in w.facts if f.scope=='C');subjects=subjects or tuple(sorted({w.records[k].subject for k in keys}))
        req=self.Request('owner',w.version,'C',tuple(r.name for r in w.roles),1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
        eb=self.Budget(max_work_units=1000000,max_edges=128,max_nodes=128,max_seeds=64,max_roles=128,max_rows=128,max_lookups=512,max_role_checks=512)
        v=self.extract(w,req,eb,owner='owner');self.assertTrue(v.complete);return v,eb
    def run_mode(self,w,v,eb,cap=10**7,limit=4096):
        if __package__:return guarded_maximal_compatibility_witnesses(w,v,eb,owner='owner',total_budget=cap,output_limit=limit)
        return _guarded_witnesses(w,v,eb,'owner',cap,limit,self.verify)
    def compiled(self,w,v,eb,cap):
        if __package__:return maximal_compatibility_witnesses(w,v,eb,owner='owner',total_budget=cap)
        return _maximal_witnesses(w,v,eb,'owner',cap,4096,'hash_topology',self.verify)
    def brute(self,w,v):
        n=len(v.edges);p=self.oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
        allowed={frozenset(x) for x in p.compatible};out=set();ids=p.ids
        for k in range(n+1):
            for vs in combinations(ids,k):
                if all(frozenset(x) in allowed for x in combinations(vs,2)) and not any(all(frozenset((a,b)) in allowed for b in vs) for a in ids if a not in vs):out.add(vs)
        return out
    def test_authored_all_exact_thresholds(self):
        entities,roles,facts=make_universe(self.h)
        for mask in range(1,1<<len(facts)):
            obs=tuple(x for i,x in enumerate(facts) if mask>>i&1);w=self.h.Map(entities,roles,obs);v,eb=self.view(w)
            r=self.run_mode(w,v,eb);truth=self.brute(w,v)
            self.assertTrue(r.complete);self.assertEqual(set(r.witnesses),truth);self.assertEqual(r.route,'compiled')
            prefix=10**7-r.remaining_before;threshold=prefix+r.compilation_charge+r.first_check_charge;fee=r.selector_work
            under=self.run_mode(w,v,eb,threshold-1);self.assertEqual(under.route,'lazy');self.assertEqual(under.gate_reason,'proved_compiled_first_check_infeasible')
            self.assertLess(under.remaining_before,under.compilation_charge+under.first_check_charge)
            zero=self.compiled(w,v,eb,threshold-1);self.assertEqual(zero.witnesses,())
            boundary=self.run_mode(w,v,eb,threshold);self.assertEqual(boundary.route,'lazy');self.assertEqual(boundary.gate_reason,'selector_overhead_boundary')
            affordable=self.run_mode(w,v,eb,threshold+fee);self.assertEqual(affordable.route,'compiled')
            self.assertGreaterEqual(affordable.remaining_after,affordable.compilation_charge+affordable.first_check_charge)
            for q in (under,boundary,affordable):self.assertTrue(set(q.witnesses)<=truth)
    def test_empty_and_cutoffs(self):
        entities,roles,facts=make_universe(self.h);w=self.h.Map(entities,roles,facts);v,eb=self.view(w);r=self.run_mode(w,v,eb);truth=self.brute(w,v)
        for cap in range(r.work+1):
            q=self.run_mode(w,v,eb,cap);self.assertLessEqual(q.work,cap);self.assertEqual(q.complete,cap==r.work);self.assertTrue(set(q.witnesses)<=truth)
        for bad in (replace(v,owner='wrong'),replace(v,complete=False),replace(v,edges=v.edges[:-1]),replace(v,scope_version='wrong')):
            q=self.run_mode(w,bad,eb);self.assertEqual(q.status,'refused');self.assertEqual(q.witnesses,())
        v,eb=self.view(w,subjects=('z',));r=self.run_mode(w,v,eb);self.assertTrue(r.complete);self.assertEqual(r.witnesses,((),))
