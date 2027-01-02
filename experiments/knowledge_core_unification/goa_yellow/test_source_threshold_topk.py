import unittest,random
from dataclasses import replace
try:
    from .source_threshold_topk import _qualified_threshold,MODES,_earlier
    from .grouped_fact_masks import _Meter
    from .benchmark_source_set_topk import make_fixture,FAMILIES,FOCUS,load_actual,exact_sets
    from .view_representation_selector import _from_verified_edges
except ImportError:
    from source_threshold_topk import _qualified_threshold,MODES,_earlier
    from grouped_fact_masks import _Meter
    from benchmark_source_set_topk import make_fixture,FAMILIES,FOCUS,load_actual,exact_sets
    from view_representation_selector import _from_verified_edges

class TestThreshold(unittest.TestCase):
    def test_exact_tie_order(self):
        for s in range(1,6):
            def key(x):return (-x[0],x[1],tuple(i for i in range(s) if x[2]>>i&1))
            candidates=[(score,obj,mask,None) for score in (1,2) for obj in ('a','b') for mask in range(1,1<<s)]
            for a in candidates:
                for b in candidates:self.assertEqual(_earlier(a,b,_Meter(100,s)),key(a)<key(b))
    def test_actual_oracle_and_caps(self):
        h,oracle,R,B,E,V=load_actual()
        for seed in (114141,114147):
            for n in (8,12):
                for f in FAMILIES:
                    w,v,eb=make_fixture(h,R,B,E,n,f,seed);rep,_=_from_verified_edges(w,v,'owner',10**7);truth=exact_sets(rep.graph,v)
                    expected=tuple((o,src,truth[o,src]) for o,src in sorted(truth,key=lambda x:(-truth[x],x))[:5])
                    for mode in MODES:
                        for cap in (500,1000,5000,100000):
                            z=_qualified_threshold(w,v,eb,'owner',cap,FOCUS,5,mode,V);r=z.result;self.assertLessEqual(r.work,cap)
                            for a in r.alternatives:
                                self.assertLessEqual(a.cardinality,truth[a.object,a.sources]);self.assertGreaterEqual(a.upper_bound,truth[a.object,a.sources])
                                if a.conditional_optimal:self.assertEqual(a.cardinality,truth[a.object,a.sources])
                            if cap==100000:self.assertTrue(r.ranking_complete,(f,mode,z))
                            if r.ranking_complete:
                                self.assertEqual(tuple((a.object,a.sources,a.cardinality) for a in r.alternatives),expected)
                                self.assertEqual(z.omission_proofs+z.selected_exact,r.singleton_count)
    def test_large_omission_and_stale(self):
        h,oracle,R,B,E,V=load_actual();w,v,eb=make_fixture(h,R,B,E,96,'many_source_ties',114153)
        ranks=[]
        for mode in MODES:
            z=_qualified_threshold(w,v,eb,'owner',10**7,FOCUS,5,mode,V);r=z.result
            self.assertTrue(r.ranking_complete);self.assertEqual(z.searched,0);self.assertEqual(z.omission_proofs,r.singleton_count)
            self.assertGreater(z.preflight_skips+z.seed_exact,60);self.assertEqual(z.decision_calls,0)
            ranks.append(tuple((a.object,a.sources,a.cardinality) for a in r.alternatives))
        self.assertEqual(ranks[0],ranks[1])
        for vv,owner,focus in ((v,'foreign',FOCUS),(replace(v,generation='stale'),'owner',FOCUS),(replace(v,edges=v.edges[:-1]),'owner',FOCUS),(v,'owner',('a0','r'))):
            self.assertFalse(_qualified_threshold(w,vv,eb,owner,100000,focus,5,'threshold_topology',V).result.ok)
if __name__=='__main__':unittest.main()
