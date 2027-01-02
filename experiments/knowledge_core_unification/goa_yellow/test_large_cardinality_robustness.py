"""Independent actual-HKB mixed-type robustness audit; no solver changes."""
import random,unittest
from itertools import combinations
from dataclasses import replace
try:
    from .large_cardinality_topology import _run,CONTRACT
    from .benchmark_large_cardinality import fixture
    from .test_grouped_fact_masks import load_actual
except ImportError:
    from large_cardinality_topology import _run,CONTRACT
    from benchmark_large_cardinality import fixture
    from test_grouped_fact_masks import load_actual

class TestLargeCardinalityRobustness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h,o,r,b,e,v=load_actual();cls.h=h;cls.oracle=staticmethod(o);cls.Request=r;cls.Budget=b;cls.extract=staticmethod(e);cls.verify=staticmethod(v)
    def run_case(self,w,v,eb,cap=10**8,rows=4096):return _run(w,v,eb,'owner',cap,rows,CONTRACT,self.verify)
    def test_mixed_typed_actual_oracle(self):
        h=self.h
        for seed in range(311271,311591):
            rng=random.Random(seed);entities={f'{a}{i}':a for a in ('T','U','V') for i in range(2)}
            roles=tuple(h.Role(f'{a}{b}{k}',a,b,bool(k)) for a in ('T','U','V') for b in ('T','U','V') for k in (0,1));byrole={r.name:r for r in roles}
            # Include all type transitions, self loops, typed cycles,
            # same-source/different-source duplicates and functional conflicts.
            prototypes=[];spec=[];n=rng.randrange(1,13)
            for i in range(n):
                if prototypes and rng.random()<.45:
                    a,p,b,s=rng.choice(prototypes)
                    q=rng.randrange(4)
                    if q==1:s=rng.choice(('s','s/1','ś','other'))
                    if q==2:b=rng.choice([x for x,t in entities.items() if t==byrole[p].target])
                else:
                    r=rng.choice(roles);a=rng.choice([x for x,t in entities.items() if t==r.domain]);b=rng.choice([x for x,t in entities.items() if t==r.target]);p=r.name;s=rng.choice(('s','s/1','ś','other'))
                prototypes.append((a,p,b,s));spec.append((a,p,b,s))
            facts=tuple(h.Fact(f'k{i:03d}','C',a,p,b,s) for i,(a,p,b,s) in enumerate(spec));w=h.Map(entities,roles,facts)
            req=self.Request('owner',w.version,'C',tuple(r.name for r in roles),1,subjects=tuple(sorted({a for a,p,b,s in spec})),expected_scope_version=w.scope_versions['C'])
            eb=self.Budget(max_work_units=10**8,max_edges=64,max_nodes=64,max_seeds=8,max_rows=64,max_roles=24,max_role_checks=256,max_lookups=256)
            v=self.extract(w,req,eb,owner='owner');self.assertTrue(v.complete);self.assertEqual(len(v.edges),n)
            q=self.oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
            allowed={frozenset(x) for x in q.compatible};truth=max(len(ks) for k in range(n+1) for ks in combinations(q.ids,k) if all(frozenset(pair) in allowed for pair in combinations(ks,2)))
            r=self.run_case(w,v,eb);self.assertTrue(r.independently_optimal);self.assertEqual(r.cardinality,truth);self.assertTrue(all(frozenset(pair) in allowed for pair in combinations(r.witness,2)))
            self.assertLessEqual(r.work,r.budget)
    def test_long_unicode_identifiers_cap(self):
        # HKB permits unbounded string lengths. Scalar unit ledger isn't a byte
        # or time bound. Exercise long common-prefix IDs and Unicode ordering.
        h=self.h;p='α'*65536;entities={p+x:'T' for x in ('a','b','c')};roles=(h.Role(p+'f','T','T',True),)
        facts=tuple(h.Fact(p+str(i),'C',p+'a',p+'f',p+b,p+s) for i,(b,s) in enumerate((('b','s'),('b','s'),('b','ś'),('c','s'),('c','ś'))));w=h.Map(entities,roles,facts)
        request=self.Request(p+'owner',w.version,'C',(p+'f',),1,subjects=(p+'a',),expected_scope_version=w.scope_versions['C'])
        eb=self.Budget(max_work_units=10000,max_edges=8,max_nodes=8,max_rows=8)
        v=self.extract(w,request,eb,owner=p+'owner');self.assertTrue(v.complete)
        r=_run(w,v,eb,p+'owner',10000,8,CONTRACT,self.verify);self.assertTrue(r.independently_optimal);self.assertEqual(r.cardinality,3)
        under=_run(w,v,eb,p+'owner',r.work-1,8,CONTRACT,self.verify);self.assertFalse(under.ok);self.assertFalse(under.witness)
        over=_run(w,v,eb,p+'owner',10000,4,CONTRACT,self.verify);self.assertFalse(over.ok);self.assertEqual(over.reason,'explicit_local_row_cap')
    def test_large_index_only_no_graph_inventory(self):
        w,v,eb,spec=fixture(self.h,self.Request,self.Budget,self.extract,4096,'irrelevant',821413)
        class GetOnly:
            def __init__(self,m):self._m=m
            def get(self,*a):return self._m.get(*a)
            def __getitem__(self,k):return self._m[k]
            def __iter__(self):raise AssertionError('global index enumeration')
            def __len__(self):raise AssertionError('global index length')
        class IndexOnly:
            def __init__(self,src):
                self.version=src.version;self.scope_versions=GetOnly(src.scope_versions);self.entities=GetOnly(src.entities);self.records=GetOnly(src.records);self.schema=GetOnly(src.schema);self.lookup=src.lookup
            def __getattr__(self,k):raise AssertionError('global/non-index field '+k)
        # No global facts, roles, dump, index length, enumeration, or other
        # Map fields exposed. Pair classifier and graph constructor patched
        # fail-closed in package import context; scratch uses actual oracle
        # separately and static dependency absence (no calls in source).
        from unittest.mock import patch
        if __package__:
            from . import fact_compatibility,operators
            with patch.object(fact_compatibility,'classify_fact_pairs',side_effect=AssertionError('pair classification')),patch.object(operators.CompatibilityGraph,'__post_init__',side_effect=AssertionError('pair graph')):
                r=self.run_case(IndexOnly(w),v,eb)
        else:r=self.run_case(IndexOnly(w),v,eb)
        self.assertTrue(r.independently_optimal);self.assertEqual(r.cardinality,1)

if __name__=='__main__':unittest.main()
