import os,unittest
from dataclasses import replace
try:
    from .logical_alternatives import *
    from .benchmark_proofs_hkb import load_core
    from .hkb_direct import bind_hkb_read
    from .law_catalog import caller_catalog_pin
    from .extraction import GraphRequest,NavigationSeed
except ImportError:
    from logical_alternatives import *
    from experiments.knowledge_core_unification.goa_yellow.benchmark_proofs_hkb import load_core
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
    from experiments.knowledge_core_unification.goa_yellow.law_catalog import caller_catalog_pin
    from experiments.knowledge_core_unification.goa_yellow.extraction import GraphRequest,NavigationSeed

@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'actual pinned HKB required')
class LogicalAlternativesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.h=load_core(os.environ['GOA_HKB_CORE_PATH']);cls.b=bind_hkb_read(cls.h.read)
    def make(self,kind):
        h=self.h;entities={x:'T' for x in ('a','b','x','y','m','n','z','q')};roles=(h.Role('head','T','T',kind=='conflict'),h.Role('edge','T','T',False),h.Role('mid','T','T',False),h.Role('step','T','T',False),h.Role('leaf','T','T',False));laws=()
        rows=[('a','head','x','source1'),('b','head','x' if kind=='same' else 'y','source2')]
        if kind=='conflict':rows.append(('a','head','y','source3'))
        if kind=='unknown':rows=[('a','head','x','source1')]
        if kind in ('flat_same','flat_distinct','nested','recursive','recursive_unknown'):
            rows=[('a','edge','m','source1'),('b','edge','n','source2'),('m','leaf','x','source3'),('n','leaf','x' if kind!='flat_distinct' else 'y','source4')]
            if kind.startswith('flat'):laws=(h.Law('L',('edge','leaf'),'head'),)
            elif kind=='nested':laws=(h.Law('L1',('edge',),'mid'),h.Law('L2',('mid','leaf'),'head'))
            else:
                rows=[('a','edge','m','source1'),('m','edge','x','source3'),('b','edge','n','source2'),('n','edge','x','source4')];laws=(h.Law('fold',('step',),'head'),h.Law('adv',('edge','head'),'step'))
                if kind!='recursive_unknown':rows.extend((('m','head','x','term1'),('n','head','x','term2')))
        w=h.Map(entities,roles,tuple(h.Fact(f'f{i}','C',a,p,b,s) for i,(a,p,b,s) in enumerate(rows)));pin,_=caller_catalog_pin(self.b,w,laws,owner='owner',context='C');cue=(1.,)+(0.,)*63
        req=GraphRequest('owner',w.version,'C',('head',),cue=cue,active_zones=(0,),min_score=.9,expected_scope_version=w.scope_versions['C']);nav=NavigationBatch('owner',w.version,'C',(NavigationSeed('a',0,cue),NavigationSeed('b',0,(1.,1e-8)+(0.,)*62),NavigationSeed('z',1,cue)))
        return w,LogicalAlternativeTask(NavigationIntent(req),pin,laws),nav
    def test_equal_cue_source_observation_invariant_not_identity(self):
        w,t,n=self.make('same');r=read_logical_alternatives(self.b,w,t,n,budget=100000)
        self.assertEqual(r.status,'invariant_conditional_over_selected',r.reason);self.assertEqual(r.invariant_conditional_values,('x',));self.assertTrue(r.every_candidate_qualified);self.assertFalse(r.identity_verified or r.execution_permitted or r.write_permitted)
        self.assertEqual(tuple(a.head_observations[0].source for a in r.alternatives),('source1','source2'))
    def test_flat_nested_recursive_and_unknown(self):
        for k in ('flat_same','flat_distinct','nested','recursive','recursive_unknown'):
            w,t,n=self.make(k);r=read_logical_alternatives(self.b,w,t,n,budget=100000)
            expected='ambiguous_conditional_alternatives' if k=='flat_distinct' else 'ambiguous_or_unresolved' if k=='recursive_unknown' else 'invariant_conditional_over_selected'
            self.assertEqual(r.status,expected,(k,r.reason,[(a.status,a.reason) for a in r.alternatives]));self.assertTrue(r.selected_batch_complete);self.assertTrue(all(a.logical_read.primary_qualified for a in r.alternatives))
            if expected=='invariant_conditional_over_selected':self.assertEqual(r.invariant_conditional_values,('x',))
            else:self.assertEqual(r.invariant_conditional_values,())
    def test_conflict_and_missing_never_invariant(self):
        for k in ('conflict','unknown'):
            w,t,n=self.make(k);r=read_logical_alternatives(self.b,w,t,n,budget=100000)
            self.assertEqual(r.status,'ambiguous_or_unresolved');self.assertEqual(r.invariant_conditional_values,());self.assertTrue(r.selected_batch_complete)
            self.assertIn('conflict' if k=='conflict' else 'unknown',tuple(a.status for a in r.alternatives))
    def test_incomplete_batch_stale_and_authority(self):
        w,t,n=self.make('flat_same');r=read_logical_alternatives(self.b,w,replace(t,navigation=replace(t.navigation,max_seeds=1)),n,budget=100000)
        self.assertFalse(r.selected_batch_complete);self.assertEqual(r.invariant_conditional_values,());self.assertFalse(r.alternatives)
        bad=replace(n,generation='foreign');r=read_logical_alternatives(self.b,w,t,bad,budget=100000);self.assertEqual(r.status,'refused')
        r=read_logical_alternatives(self.b,w,replace(t,laws=()),n,budget=100000);self.assertFalse(r.every_candidate_qualified);self.assertEqual(r.invariant_conditional_values,())
        with self.assertRaises(ValueError):replace(t,navigation=replace(t.navigation,source_group='source1'))
    def test_all_policies_same_semantics_caps(self):
        w,t,n=self.make('nested');version=w.version
        for p in POLICIES:
            for cap in (0,128,1024,4096,8192,100000):
                r=read_logical_alternatives(self.b,w,t,n,budget=cap,policy=p);self.assertLessEqual(r.work,cap);self.assertEqual(w.version,version)
                if r.invariant_conditional_values:self.assertEqual(r.invariant_conditional_values,('x',));self.assertTrue(r.every_candidate_qualified and r.selected_batch_complete)
                if cap==100000:self.assertEqual(r.status,'invariant_conditional_over_selected',p)
    def test_near_tie_batch_order_and_no_external_result(self):
        w,t,n=self.make('flat_distinct');r=read_logical_alternatives(self.b,w,t,n,budget=100000,policy='observed_first')
        self.assertEqual(tuple(a.subject for a in r.alternatives),('a','b'));self.assertGreaterEqual(r.alternatives[0].score,r.alternatives[1].score)
        with self.assertRaises(ValueError):read_logical_alternatives(self.b,w,t,r.navigation,budget=100000)

if __name__=='__main__':unittest.main()
