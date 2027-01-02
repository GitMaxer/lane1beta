import unittest,random
from itertools import product
from dataclasses import replace
try:
    from .source_set_topk import _heap_multi,_dp_multi,_qualified_source_sets,_lex_less,MODES
    from .grouped_fact_masks import _Meter,_Budget
    from .benchmark_focus_topk import make_fixture,FAMILIES,FOCUS,load_actual
    from .view_representation_selector import _from_verified_edges
except ImportError:
    from source_set_topk import _heap_multi,_dp_multi,_qualified_source_sets,_lex_less,MODES
    from grouped_fact_masks import _Meter,_Budget
    from benchmark_focus_topk import make_fixture,FAMILIES,FOCUS,load_actual
    from view_representation_selector import _from_verified_edges

def exact_sets(graph,view):
    byid={e.id:e for e in view.edges};focal={i:byid[k].object for i,k in enumerate(graph.ids) if (byid[k].subject,byid[k].predicate)==FOCUS}
    best={}
    for mask in range(1<<graph.size):
        vals={obj for i,obj in focal.items() if mask>>i&1}
        if len(vals)!=1:continue
        if all((graph.rows[i]&(mask^(1<<i)))==(mask^(1<<i)) for i in range(graph.size) if mask>>i&1):
            o=next(iter(vals));src=tuple(sorted({byid[graph.ids[i]].source for i in range(graph.size) if mask>>i&1}))
            best[o,src]=max(best.get((o,src),0),mask.bit_count())
    return best

class TestSourceSets(unittest.TestCase):
    def test_exact_heap_dp_and_lex(self):
        for s in range(1,7):
            tuples=lambda mask:tuple(i for i in range(s) if mask>>i&1)
            for a in range(1<<s):
                for b in range(1<<s):self.assertEqual(_lex_less(a,b,_Meter(100,s)),tuples(a)<tuples(b))
            for counts in product(range(1,4),repeat=s):
                exact=sorted(((sum(counts[i] for i in range(s) if mask>>i&1),mask) for mask in range(1<<s) if mask.bit_count()>=2),key=lambda x:(-x[0],tuples(x[1])))
                for k in (1,3,5,16):
                    for method in (_heap_multi,_dp_multi):
                        out,ok,_=method(counts,k,_Meter(100000,s));self.assertTrue(ok);self.assertEqual(out,tuple(exact[:k]))
    def test_large_source_sets_cutoff(self):
        rng=random.Random(113151)
        for s in (8,32,64,65,128,512):
            counts=tuple(rng.randrange(1,10) for _ in range(s))
            a,ok,_=_heap_multi(counts,5,_Meter(10**7,s));self.assertTrue(ok)
            b,ok,_=_dp_multi(counts,5,_Meter(10**7,s));self.assertTrue(ok);self.assertEqual(a,b)
            for cap in (0,10,50,100,500,5000):
                for method in (_heap_multi,_dp_multi):
                    m=_Meter(cap,s)
                    try:x,ok,u=method(counts,5,m)
                    except _Budget:continue
                    self.assertLessEqual(m.work,cap)
                    if ok:self.assertEqual(x,a)
                    for score,mask in x:self.assertGreaterEqual(mask.bit_count(),2);self.assertEqual(score,sum(c for i,c in enumerate(counts) if mask>>i&1))
    def test_actual(self):
        h,oracle,R,B,E,V=load_actual()
        for seed in (113141,113147):
            for n in (8,12):
                for f in FAMILIES:
                    w,v,eb=make_fixture(h,R,B,E,n,f,seed);rep,_=_from_verified_edges(w,v,'owner',10**7);truth=exact_sets(rep.graph,v)
                    expected=tuple((o,src,truth[o,src]) for o,src in sorted(truth,key=lambda x:(-truth[x],x))[:5])
                    for mode in MODES:
                        for cap in (500,1000,5000,100000):
                            z=_qualified_source_sets(w,v,eb,'owner',cap,FOCUS,5,mode,V);self.assertLessEqual(z.work,cap)
                            for a in z.alternatives:
                                self.assertLessEqual(a.cardinality,truth[a.object,a.sources]);self.assertGreaterEqual(a.upper_bound,truth[a.object,a.sources])
                                if a.conditional_optimal:self.assertEqual(a.cardinality,truth[a.object,a.sources])
                            if cap==100000:self.assertTrue(z.ranking_complete,(f,mode,z))
                            if z.ranking_complete:self.assertEqual(tuple((a.object,a.sources,a.cardinality) for a in z.alternatives),expected)
    def test_stale_focus(self):
        h,oracle,R,B,E,V=load_actual();w,v,eb=make_fixture(h,R,B,E,12,'triangle',113153)
        for vv,owner,focus in ((v,'foreign',FOCUS),(replace(v,generation='stale'),'owner',FOCUS),(replace(v,edges=v.edges[:-1]),'owner',FOCUS),(v,'owner',('a0','r'))):
            self.assertFalse(_qualified_source_sets(w,vv,eb,owner,100000,focus,5,'topology_heap',V).ok)
    def test_many_sources_actual_and_random(self):
        if __package__:from .benchmark_source_set_topk import make_fixture as extended
        else:from benchmark_source_set_topk import make_fixture as extended
        h,oracle,R,B,E,V=load_actual()
        for f in ('many_source_ties','skew_source_weights'):
            w,v,eb=extended(h,R,B,E,96,f,113157)
            ranks=[]
            for mode in MODES:
                z=_qualified_source_sets(w,v,eb,'owner',10**7,FOCUS,5,mode,V)
                self.assertTrue(z.ranking_complete,(f,mode,z.reason))
                self.assertGreater(z.total_signatures,1000000 if f=='many_source_ties' else 10)
                ranks.append(tuple((a.object,a.sources,a.cardinality) for a in z.alternatives))
            self.assertEqual(len(set(ranks)),1)
        rng=random.Random(113163)
        for trial in range(60):
            n=rng.randrange(5,11);entities={f'a{i}':'T' for i in range(6)}
            roles=(h.Role('f','T','T',True),h.Role('f2','T','T',True),h.Role('r','T','T',False));obs=[]
            for i in range(n):
                if i<2:a,p,b='a0','f',f'a{i+1}'
                else:a,p,b=f'a{rng.randrange(6)}',rng.choice(('f','f2','r')),f'a{rng.randrange(6)}'
                obs.append(h.Fact(f'r{i:04d}','C',a,p,b,f's{rng.randrange(4)}'))
            w=h.Map(entities,roles,tuple(obs));subjects=tuple(sorted({e.subject for e in obs}))
            req=R('owner',w.version,'C',tuple(r.name for r in roles),1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
            eb=B(max_work_units=100000,max_edges=n,max_nodes=32,max_seeds=16,max_roles=16,max_rows=n,max_lookups=128,max_role_checks=128)
            v=E(w,req,eb,owner='owner');rep,_=_from_verified_edges(w,v,'owner',100000);truth=exact_sets(rep.graph,v)
            expected=tuple((o,src,truth[o,src]) for o,src in sorted(truth,key=lambda x:(-truth[x],x))[:5])
            for mode in MODES:
                z=_qualified_source_sets(w,v,eb,'owner',100000,FOCUS,5,mode,V)
                self.assertTrue(z.ranking_complete,(trial,mode,z));self.assertEqual(z.total_signatures,len(truth))
                self.assertEqual(tuple((a.object,a.sources,a.cardinality) for a in z.alternatives),expected)
if __name__=='__main__':unittest.main()
