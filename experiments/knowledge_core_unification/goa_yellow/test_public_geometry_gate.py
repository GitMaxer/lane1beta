"""Public explicit exact sparse navigation and geometry-only gate; actual pinned HKB."""
import os,struct,unittest
from dataclasses import replace
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .extraction import NavigationSeed
from .navigation_multirole import RoleReadConstraint
from .navigation_read import NavigationIntent
from .cognitive_menu import dispatch,ScreenedNavigationIntent,CompleteGeometryGateIntent,ResourceHint
from .fast_menu import dispatch as fast_dispatch
from .test_navigation_screen import fixture,signature
from .test_navigation_multirole import fixture as multifix,single_intent
from .test_navigation_overflow_gate import panel,oracle

class TestPublicGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def read(self,w,i,n,method='exact_sparse',cap=1000000,**kw):
        return dispatch(w,ScreenedNavigationIntent(i,method),navigation=n,hkb_binding=self.b,budget=cap,**kw)
    def test_optin_public_parity_and_budget(self):
        for k,kind in enumerate(('dense','medium','sparse','near','equal','negative','subnormal','unknown','conflict','mixed_zone','crowded','boundary_noise','tiny_cue')):
            for j in range(3):
                w,i,n=fixture(self.c,829031+k*100+j,(32,64,128)[j],kind)
                if j==1:i=replace(i,source_group='absent-source')
                if j==2:i=replace(i,object='v2',max_seeds=1)
                exact=self.read(w,i,n,'exact');truth=exact.result.read;best={a.subject:a for a in truth.alternatives}
                actual=self.read(w,i,n)
                self.assertEqual(signature(actual.result.read),signature(truth))
                self.assertEqual(tuple(struct.pack('>d',a.score) for a in actual.result.read.alternatives),tuple(struct.pack('>d',a.score) for a in truth.alternatives))
                self.assertEqual((actual.result.qualified_subjects,actual.result.scanned_candidates,actual.result.verified_candidate_set),
                                 (exact.result.qualified_subjects,exact.result.scanned_candidates,exact.result.verified_candidate_set))
                for cap in (0,1,1024,8192,16384,32768,65536,1000000):
                    r=self.read(w,i,n,cap=cap)
                    self.assertLessEqual(r.charged,r.effective_budget);self.assertLessEqual(r.effective_budget,cap)
                    self.assertFalse(r.execution_permitted or r.result.read.identity_verified or r.result.read.execution_permitted)
                    if r.result.read.selected_batch_complete:
                        self.assertTrue(r.result.verified_candidate_set);self.assertEqual(signature(r.result.read),signature(truth))
                    for a in r.result.read.alternatives:
                        self.assertTrue(r.result.verified_candidate_set);self.assertIn(a.subject,best)
                        if a.reason!='slot_not_closed':self.assertEqual(a,best[a.subject])
                        else:self.assertFalse(a.observations or a.values)
    def test_current_binding_sources_domain_and_invalid_candidates(self):
        w,i,n=multifix(self.c,925041,6,6,64,'heterogeneous')
        for c in i.constraints:
            single=single_intent(i,c)
            a=self.read(w,single,n);b=self.read(w,single,n,'exact')
            self.assertEqual(signature(a.result.read),signature(b.result.read))
        x=w.revise(add=(self.c.Fact('later','foreign','s0','r0','v8','source-b'),))
        single=single_intent(i,i.constraints[0])
        self.assertEqual(self.read(x,single,n).status,'refused')
        for bad in (replace(n,context='foreign'),replace(n,owner='foreign-owner'),replace(n,generation='stale')):
            self.assertEqual(self.read(w,single,bad).status,'refused')
        self.assertEqual(self.read(w,replace(single,request=replace(single.request,expected_scope_version='wrong')),n).status,'refused')
        for cand in (None,NavigationSeed('unknown',1,single.request.cue),NavigationSeed('s0',-1,single.request.cue),
                     NavigationSeed('s0',1,(0.,)*64),NavigationSeed('s0',1,tuple(float('nan') for _ in range(64))),
                     NavigationSeed('s0',1,(10**400,)*64),NavigationSeed('s0',1,(1.,)*63)):
            z=replace(n,candidates=n.candidates+(cand,))
            a=self.read(w,single,z);b=self.read(w,single,z,'exact')
            self.assertEqual(signature(a.result.read),signature(b.result.read));self.assertFalse(a.result.read.selected_batch_complete)
        r=self.read(w,single,n,cap=1000000,resources=ResourceHint(single.request.owner,w.version,10,250))
        self.assertLessEqual(r.charged,r.effective_budget)
        self.assertLess(r.effective_budget,1000000)
    def test_explicit_gate_only_not_partial_navigation(self):
        for k,kind in enumerate(('crowded','tie','duplicate','sparse','unknown','malformed','zone','zero_hit')):
            w,i,n=panel(self.c,30700+k,64,kind)
            # Geometry-only gate forbids slot source/value filters explicitly.
            with self.assertRaises(ValueError):CompleteGeometryGateIntent(i)
            i=replace(i,constraints=tuple(RoleReadConstraint(c.role) for c in i.constraints))
            intent=CompleteGeometryGateIntent(i,'early_sparse');valid,best,ordered=oracle(w,i,n)
            for cap in (0,1,4096,16384,32768,1000000):
                r=dispatch(w,intent,budget=cap,navigation=n,hkb_binding=self.b)
                self.assertLessEqual(r.charged,r.effective_budget);self.assertFalse(r.execution_permitted or r.independently_certified)
                self.assertEqual(r.purpose,'complete_geometry_gate_only')
                if r.status=='overflow_witness':
                    self.assertFalse(r.result.hits or r.result.role_partition);self.assertIsNone(r.result.exact_qualified_count)
                    self.assertEqual(r.result.lower_bound,i.max_seeds+1)
                    self.assertLessEqual({n.candidates[j].subject for j in r.result.overflow_witness_indices},set(best))
                elif r.status=='complete':
                    self.assertTrue(valid and len(best)<=i.max_seeds)
                    self.assertEqual(tuple(h.subject for h in r.result.hits),ordered)
                elif cap==1000000:self.assertFalse(valid and len(best)<=i.max_seeds)
            if len(best)>i.max_seeds:
                # The ordinary exact_sparse navigation contract still returns
                # existing ranked partial alternatives, not overflow-only.
                a=self.read(w,single_intent(i,i.constraints[0]),n)
                self.assertTrue(a.result.read.alternatives);self.assertFalse(a.result.read.selected_batch_complete)
                self.assertEqual(a.status,'alternatives_incomplete')
            a=dispatch(w,intent,budget=1000000,navigation=n,hkb_binding=self.b)
            b=fast_dispatch(w,intent,budget=1000000,navigation=n,hkb_binding=self.b)
            self.assertEqual(a,b)
    def test_gate_requires_exact_scope_and_actual_binding(self):
        w,i,n=panel(self.c,99,64,'crowded')
        i=replace(i,constraints=tuple(RoleReadConstraint(c.role) for c in i.constraints))
        with self.assertRaises(ValueError):CompleteGeometryGateIntent(replace(i,request=replace(i.request,expected_scope_version=None)))
        intent=CompleteGeometryGateIntent(i)
        for kwargs in (dict(navigation=n),dict(hkb_binding=self.b),dict(navigation=replace(n,context='foreign'),hkb_binding=self.b)):
            r=dispatch(w,intent,budget=1000000,**kwargs);self.assertEqual(r.status,'refused')
        bad=CompleteGeometryGateIntent(replace(i,request=replace(i.request,expected_scope_version='wrong')))
        r=dispatch(w,bad,budget=1000000,navigation=n,hkb_binding=self.b)
        self.assertEqual(r.status,'refused')
        x=w.revise(add=(self.c.Fact('new','foreign','s0','r0','v8','source-b'),))
        r=dispatch(x,intent,budget=1000000,navigation=n,hkb_binding=self.b)
        self.assertEqual(r.status,'refused')

if __name__=='__main__':unittest.main()
