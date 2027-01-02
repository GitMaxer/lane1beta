import unittest,random
from dataclasses import replace
try:
    from .focus_topk import _qualified_focus,MODES
    from .benchmark_focus_topk import make_fixture,FAMILIES,FOCUS,exact_objects,load_actual
    from .view_representation_selector import _from_verified_edges
except ImportError:
    from focus_topk import _qualified_focus,MODES
    from benchmark_focus_topk import make_fixture,FAMILIES,FOCUS,exact_objects,load_actual
    from view_representation_selector import _from_verified_edges

class TestFocusTopK(unittest.TestCase):
    def test_fresh_brute_and_cutoff(self):
        h,oracle,R,B,E,V=load_actual()
        for seed in (112141,112147):
            for n in (8,12):
                for f in FAMILIES:
                    w,v,eb=make_fixture(h,R,B,E,n,f,seed);rep,_=_from_verified_edges(w,v,'owner',10**7);self.assertTrue(rep.ok)
                    truth=exact_objects(rep.graph,v);expected=tuple(sorted(truth,key=lambda o:(-truth[o],o))[:3])
                    for mode in MODES:
                        for cap in (500,1000,5000,100000):
                            z=_qualified_focus(w,v,eb,'owner',cap,FOCUS,3,mode,V);self.assertLessEqual(z.work,cap)
                            for a in z.alternatives:
                                self.assertLessEqual(a.cardinality,truth[a.object]);self.assertGreaterEqual(a.upper_bound,truth[a.object])
                                if a.conditional_optimal:self.assertEqual(a.cardinality,truth[a.object])
                            if cap==100000:self.assertTrue(z.ranking_complete,(f,mode,z.reason,z))
                            if z.ranking_complete:self.assertEqual(tuple(a.object for a in z.alternatives),expected)
    def test_stale_focus_omission(self):
        h,oracle,R,B,E,V=load_actual();w,v,eb=make_fixture(h,R,B,E,12,'triangle',112151)
        for vv,owner,focus in ((v,'foreign',FOCUS),(replace(v,generation='stale'),'owner',FOCUS),(replace(v,edges=v.edges[:-1]),'owner',FOCUS),(v,'owner',('a0','r'))):
            z=_qualified_focus(w,vv,eb,owner,100000,focus,3,'topology',V);self.assertFalse(z.ok)
    def test_budget_every_boundary(self):
        h,oracle,R,B,E,V=load_actual();w,v,eb=make_fixture(h,R,B,E,8,'source_ties',112153)
        full=_qualified_focus(w,v,eb,'owner',100000,FOCUS,3,'topology',V);self.assertTrue(full.ranking_complete)
        for cap in range(0,full.work+1,7):
            z=_qualified_focus(w,v,eb,'owner',cap,FOCUS,3,'topology',V);self.assertLessEqual(z.work,cap)
            if z.ranking_complete:self.assertEqual(tuple((a.object,a.cardinality) for a in z.alternatives),tuple((a.object,a.cardinality) for a in full.alternatives))
    def test_random_actual_mixed_roles_and_sources(self):
        h,oracle,R,B,E,V=load_actual();rng=random.Random(112163)
        for trial in range(80):
            n=rng.randrange(5,11);entities={f'a{i}':'T' for i in range(6)}
            roles=(h.Role('f','T','T',True),h.Role('f2','T','T',True),h.Role('r','T','T',False));obs=[]
            for i in range(n):
                if i<2:a,p,b='a0','f',f'a{i+1}'
                else:a,p,b=f'a{rng.randrange(6)}',rng.choice(('f','f2','r')),f'a{rng.randrange(6)}'
                obs.append(h.Fact(f'r{i:04d}','C',a,p,b,f's{rng.randrange(3)}'))
            w=h.Map(entities,roles,tuple(obs));subjects=tuple(sorted({e.subject for e in obs}))
            req=R('owner',w.version,'C',tuple(r.name for r in roles),1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
            eb=B(max_work_units=100000,max_edges=n,max_nodes=32,max_seeds=16,max_roles=16,max_rows=n,max_lookups=128,max_role_checks=128)
            v=E(w,req,eb,owner='owner');self.assertTrue(v.complete)
            rep,_=_from_verified_edges(w,v,'owner',100000);truth=exact_objects(rep.graph,v)
            for mode in MODES:
                z=_qualified_focus(w,v,eb,'owner',100000,FOCUS,3,mode,V)
                self.assertTrue(z.ranking_complete,(trial,mode,z))
                self.assertEqual(tuple((a.object,a.cardinality) for a in z.alternatives),tuple((o,truth[o]) for o in sorted(truth,key=lambda o:(-truth[o],o))[:3]))
if __name__=='__main__':unittest.main()
