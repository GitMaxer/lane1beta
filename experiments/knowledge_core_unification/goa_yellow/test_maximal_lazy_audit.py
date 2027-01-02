import unittest,random
from itertools import combinations
from dataclasses import replace
try:
    from .maximal_lazy_audit import *
    from .maximal_lazy_audit import _maximal_lazy,_Strategy
    from .maximal_topology import _Ledger,_canonical,_audit_rows,_maximal
    from .proposition_diversity import _actual_entries
    from .grouped_fact_masks import _Refuse
    from .test_grouped_fact_masks import load_actual,make_universe
    from .benchmark_maximal_topology import make_fixture
except ImportError:
    from maximal_lazy_audit import *
    from maximal_lazy_audit import _maximal_lazy,_Strategy,_lazy_witnesses
    from maximal_topology import _Ledger,_canonical,_audit_rows,_maximal
    from proposition_diversity import _actual_entries
    from grouped_fact_masks import _Refuse
    from test_grouped_fact_masks import load_actual,make_universe
    from benchmark_maximal_topology import make_fixture

class TestMaximalLazyAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h,o,r,b,e,v=load_actual();cls.h=h;cls.oracle=staticmethod(o);cls.Request=r;cls.Budget=b;cls.extract=staticmethod(e);cls.verify=staticmethod(v)
    def view(self,w,subjects=None):
        keys=tuple(f.key for f in w.facts if f.scope=='C');subjects=subjects or tuple(sorted({w.records[k].subject for k in keys}))
        req=self.Request('owner',w.version,'C',tuple(r.name for r in w.roles),1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
        eb=self.Budget(max_work_units=1000000,max_edges=128,max_nodes=128,max_seeds=64,max_roles=128,max_rows=128,max_lookups=512,max_role_checks=512)
        v=self.extract(w,req,eb,owner='owner');self.assertTrue(v.complete);return v,eb
    def run_mode(self,w,v,eb,mode='hash_topology',strategy='lazy',cap=10**7,limit=4096):
        if __package__:return maximal_compatibility_witnesses_lazy(w,v,eb,owner='owner',total_budget=cap,mode=mode,strategy=strategy,output_limit=limit)
        return _lazy_witnesses(w,v,eb,'owner',cap,limit,mode,strategy,self.verify)
    def brute(self,w,v):
        n=len(v.edges);p=self.oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
        allowed={frozenset(x) for x in p.compatible};out=set();ids=p.ids
        for k in range(n+1):
            for vs in combinations(ids,k):
                if all(frozenset(x) in allowed for x in combinations(vs,2)) and not any(all(frozenset((a,b)) in allowed for b in vs) for a in ids if a not in vs):out.add(vs)
        return out
    def test_authored_all_candidate_subset_audit_parity(self):
        entities,roles,facts=make_universe(self.h)
        for mask in range(1,1<<len(facts)):
            obs=tuple(x for i,x in enumerate(facts) if mask>>i&1);w=self.h.Map(entities,roles,obs);v,eb=self.view(w)
            l=_Ledger(100000,len(v.edges));m=l.channel('a');actual,_=_actual_entries(w,v,m);es,_=_canonical(actual,m)
            before=m.work;rows=_audit_rows(es,m);self.assertEqual(m.work-before,compilation_charge(len(es),sum(e.functional for e in es),l.words))
            for s in range(1<<len(es)):
                def run(fn,arg):
                    meter=_Ledger(100000,len(es)).channel('c')
                    try:return fn(s,arg,meter)
                    except _Refuse:return 'nonclique'
                self.assertEqual(run(_maximal_lazy,es),run(_maximal,rows),(mask,s))
            truth=self.brute(w,v)
            for mode in ('hash_topology','sorted_topology'):
                for strategy in ('lazy','adaptive'):
                    r=self.run_mode(w,v,eb,mode,strategy);self.assertTrue(r.complete);self.assertEqual(set(r.witnesses),truth)
    def test_all_directed_arcs_four_subjects(self):
        h=self.h;entities={x:'T' for x in 'abcd'};roles=(h.Role('r','T','T',False),)
        all_arcs=tuple(h.Fact(f'k{i:02d}','C',a,'r',b,'one') for i,(a,b) in enumerate((a,b) for a in entities for b in entities if a!=b))
        for mask in range(1,1<<len(all_arcs)):
            obs=tuple(e for i,e in enumerate(all_arcs) if mask>>i&1);w=h.Map(entities,roles,obs);v,eb=self.view(w)
            truth=self.brute(w,v);r=self.run_mode(w,v,eb);self.assertTrue(r.complete);self.assertEqual(set(r.witnesses),truth)
    def test_fresh_actual_and_switch(self):
        rng=random.Random(91117)
        if __package__:
            from .benchmark_maximal_topology import FAMILIES
        else:
            from benchmark_maximal_topology import FAMILIES
        for i in range(48):
            n=rng.randrange(2,11);n+=n%2;f=rng.choice(FAMILIES)
            w,v,eb=make_fixture(self.h,self.Request,self.Budget,self.extract,n,f,91117+i);truth=self.brute(w,v)
            for strategy in ('lazy','adaptive'):
                r=self.run_mode(w,v,eb,strategy=strategy);self.assertTrue(r.complete);self.assertEqual(set(r.witnesses),truth)
        w,v,eb=make_fixture(self.h,self.Request,self.Budget,self.extract,64,'functional_product',91117)
        r=self.run_mode(w,v,eb,strategy='adaptive',cap=1000000,limit=32);self.assertEqual(r.status,'output_limit')
        self.assertTrue(r.switched);self.assertGreater(r.lazy_checks,0);self.assertGreater(r.compiled_checks,0);self.assertGreaterEqual(r.signed_excess,r.compilation_charge)
    def test_cutoffs_and_tamper(self):
        entities,roles,facts=make_universe(self.h);w=self.h.Map(entities,roles,facts);v,eb=self.view(w)
        truth=self.brute(w,v)
        for strategy in ('lazy','adaptive'):
            r=self.run_mode(w,v,eb,strategy=strategy);self.assertTrue(r.complete)
            for cap in range(r.work+1):
                q=self.run_mode(w,v,eb,strategy=strategy,cap=cap)
                self.assertLessEqual(q.work,cap);self.assertEqual(q.complete,cap==r.work);self.assertTrue(set(q.witnesses)<=truth)
            for bad in (replace(v,owner='wrong'),replace(v,complete=False),replace(v,edges=v.edges[:-1]),replace(v,scope_version='wrong')):
                q=self.run_mode(w,bad,eb,strategy=strategy);self.assertEqual(q.status,'refused');self.assertEqual(q.witnesses,())
