import os
import unittest
from .benchmark_pipeline import load_actual
from .navigation_read import NavigationIntent,read_navigation
from .extraction import GraphRequest,NavigationBatch,NavigationSeed

@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'requires exact external HKB Ultimate core')
class NavigationReadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.h=load_actual(os.environ['GOA_HKB_CORE_PATH'])
    def fixture(self,*,same=False,clash=False,scale=0):
        h=self.h;entities={'a':'T','b':'T','x':'T','y':'T'}
        facts=[h.Fact('fa','C','a','r','x','source1'),h.Fact('fb','C','b','r','x' if same else 'y','source2')]
        if clash:facts.append(h.Fact('fc','C','a','r','y','source3'))
        for i in range(scale):entities[f'bg{i}']='T';facts.append(h.Fact(f'bg{i}','OTHER',f'bg{i}','r','x','bg'))
        w=h.Map(entities,(h.Role('r','T','T'),),tuple(facts));cue=(1.,)+(0.,)*63
        q=GraphRequest('owner',w.version,'C',('r',),1,cue=cue,active_zones=(0,),min_score=.5,expected_scope_version=w.scope_versions['C'])
        nav=NavigationBatch('owner',w.version,'C',(NavigationSeed('a',0,cue),NavigationSeed('b',0,cue),NavigationSeed('x',1,cue)))
        return w,q,nav
    def test_equal_cue_distinct_sources_ambiguity(self):
        w,q,nav=self.fixture();r=read_navigation(w,NavigationIntent(q),nav,budget=1024)
        self.assertEqual(r.status,'ambiguous');self.assertEqual(tuple(a.values for a in r.alternatives),(('x',),('y',)))
        self.assertEqual(tuple(a.observations[0].source for a in r.alternatives),('source1','source2'))
        self.assertFalse(r.identity_verified or r.execution_permitted)
        self.assertTrue(r.selected_batch_complete)
    def test_same_value_invariant_not_identity(self):
        w,q,nav=self.fixture(same=True);r=read_navigation(w,NavigationIntent(q),nav,budget=1024)
        self.assertEqual(r.status,'invariant_over_selected');self.assertEqual(r.invariant_values,('x',));self.assertFalse(r.identity_verified)
        self.assertTrue(all(not x.identity_verified for x in r.alternatives))
    def test_source_filter_cannot_hide_conflict(self):
        w,q,nav=self.fixture(clash=True);r=read_navigation(w,NavigationIntent(q,source_group='source1'),nav,budget=1024)
        self.assertEqual(r.status,'ambiguous_or_unresolved')
        self.assertEqual(r.alternatives[0].status,'conflict')
        self.assertEqual(r.alternatives[0].values,())
        self.assertEqual(len(r.alternatives[0].observations),2)
        self.assertEqual(r.alternatives[1].reason,'requested_source_not_observed')
    def test_budget_truncation_and_stale(self):
        w,q,nav=self.fixture(same=True)
        r=read_navigation(w,NavigationIntent(q,max_seeds=1),nav,budget=1024)
        self.assertEqual(r.status,'alternatives_incomplete');self.assertEqual(r.invariant_values,())
        for cap in range(0,320,7):
            r=read_navigation(w,NavigationIntent(q),nav,budget=cap)
            self.assertLessEqual(r.work_units,cap);self.assertFalse(r.identity_verified or r.execution_permitted)
        changed=w.revise(retract=('fa',))
        self.assertEqual(read_navigation(changed,NavigationIntent(q),nav,budget=1024).status,'refused')
    def test_unrelated_global_scale_not_work(self):
        outputs=[]
        for n in (0,2048):
            w,q,nav=self.fixture(scale=n);r=read_navigation(w,NavigationIntent(q),nav,budget=1024)
            outputs.append((r.status,r.work_units,tuple(a.values for a in r.alternatives)))
        self.assertEqual(*outputs)
