"""Actual public resource cap admission against caller type/method spoofing."""
import os,unittest
from dataclasses import replace
from unittest.mock import patch
from . import cognitive_menu as M,fast_menu as F
from .hkb_direct import bind_hkb_read
from .benchmark_proofs_hkb import load_core
from .law_catalog import caller_catalog_pin,issue_law_catalog
from .proofs import Query
from .fact_dispatch import FactOnlyQuery
from .benchmark_logical_alternatives import make as alt_fixture
from .test_context_comparison import fixture as ctx_fixture
from .extraction import GraphRequest

class Inflated(M.ResourceHint):
    def limit(self,base,owner,generation):return base+1024
class Bomb(M.ResourceHint):
    def limit(self,*args):raise AssertionError('unadmitted subclass dispatch')
class Spoof:
    def __eq__(self,other):return True
    def __ne__(self,other):return False

@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'actual pinned HKB required')
class ResourceHintAdmission(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=load_core(os.environ['GOA_HKB_CORE_PATH']);cls.b=bind_hkb_read(cls.h.read)
    def cases(self):
        h=self.h;owner='owner';scope='C'
        w=h.Map({'a':'T','b':'T','c':'T'},(h.Role('x','T','T',False),h.Role('head','T','T',False),h.Role('step','T','T',False)),
                (h.Fact('x1',scope,'a','x','b','body1'),h.Fact('x2',scope,'b','x','c','body2'),h.Fact('h1',scope,'a','head','b','head')))
        q=Query('a','head');law=h.Law('flat',('x',),'head');laws=(law,)
        pin,_=caller_catalog_pin(self.b,w,laws,owner=owner,context=scope)
        cat=issue_law_catalog(self.b,w,laws,pin).catalog;t=M.LogicalTask(pin,laws,q)
        sel=cat.select(w,pin,q.predicate)
        request=GraphRequest(owner,w.version,scope,('head','x'),subjects=('a',),expected_scope_version=w.scope_versions[scope])
        cases=[
            ('strict',w,M.RelationIntent(owner,w.version,scope,q),None,owner),
            ('visible',w,M.RelationIntent(owner,w.version,scope,q,laws,True,'hkb_visible'),None,owner),
            ('observation',w,M.ObservationIntent(pin,cat,FactOnlyQuery('a','head','observed_fact_only')),None,owner),
            ('observed_raw',w,M.ObservationIntent(pin,cat,FactOnlyQuery('a','head','observed_fact_only'),True,laws),None,owner),
            ('logical',w,t,None,owner),('logical_reuse',w,M.LogicalReuseIntent(t),None,owner),
            ('nested_cuts',w,M.SourceCutsIntent(pin,cat,laws,q,'b'),None,owner),
            ('refinement',w,M.HypothesisRefinementIntent(pin,laws,sel,q),None,owner),
            ('graph',w,M.GraphIntent(request),None,owner)]
        recursive=(h.Law('fold',('step',),'head'),h.Law('advance',('x','head'),'step'),law)
        rp,_=caller_catalog_pin(self.b,w,recursive,owner=owner,context=scope)
        cases.append(('recursive_cuts',w,M.RecursiveSourceCutsIntent(rp,recursive,q,'b'),None,owner))
        cases.append(('recursive',w,M.RecursiveIntent(rp,recursive,q,operator='static_portfolio'),None,owner))
        aw,at,nav,*_=alt_fixture(self.b,h,373101,'flat_same',2)
        for pol in ('sequential','shared_sequential'):
            cases.append(('alt_'+pol,aw,M.LogicalAlternativesIntent(at,policy=pol),nav,at.pin.owner))
        cw,ct=ctx_fixture(h,373101,2,2,3,'heterogeneous')
        for mode in ('full_pairs','groups'):
            cases.append(('context_'+mode,cw,M.ContextReadIntent(ct,mode=mode),None,ct.owner))
        return cases
    def test_subclasses_refuse_before_mode_dispatch_all_families(self):
        for name,w,i,nav,owner in self.cases():
            for menu in (M,F):
                for hint in (Inflated(owner,w.version,0,256),Bomb(owner,w.version,256,0)):
                    for cap in (0,1,1024):
                        with self.subTest(name=name,menu=menu.__name__,cap=cap):
                            r=menu.dispatch(w,i,budget=cap,resources=hint,hkb_binding=self.b,navigation=nav)
                            self.assertEqual((r.status,r.reason,r.effective_budget,r.charged,r.result),('refused','invalid_resource_hint',0,0,None))
    def test_forged_instance_override_ignored_and_owner_type_rejected(self):
        for name,w,i,nav,owner in self.cases():
            for menu in (M,F):
                hint=M.ResourceHint(owner,w.version,0,0)
                object.__setattr__(hint,'limit',lambda *args:1024)
                r=menu.dispatch(w,i,budget=0,resources=hint,hkb_binding=self.b,navigation=nav)
                self.assertEqual(r.effective_budget,0);self.assertEqual(r.charged,0)
                for bad in (M.ResourceHint(Spoof(),w.version,256,0),M.ResourceHint(owner,Spoof(),256,0)):
                    r=menu.dispatch(w,i,budget=0,resources=bad,hkb_binding=self.b,navigation=nav)
                    self.assertEqual((r.status,r.reason,r.charged,r.result),('refused','invalid_resource_hint',0,None))
    def test_post_limit_check_defends_invalid_return(self):
        _,w,i,nav,owner=self.cases()[0];hint=M.ResourceHint(owner,w.version,256,0)
        for menu in (M,F):
            for value in (1024,-1,True,0.5):
                with patch.object(M.ResourceHint,'limit',return_value=value):
                    r=menu.dispatch(w,i,budget=16,resources=hint,hkb_binding=self.b,navigation=nav)
                self.assertEqual((r.status,r.reason,r.charged,r.result),('refused','invalid_resource_hint',0,None))
    def test_valid_exact_resource_caps_and_fast_full_equal(self):
        for name,w,i,nav,owner in self.cases():
            for cap in (0,64,1024):
                hint=M.ResourceHint(owner,w.version,128,64)
                a=M.dispatch(w,i,budget=cap,resources=hint,hkb_binding=self.b,navigation=nav)
                d=F.dispatch(w,i,budget=cap,resources=hint,hkb_binding=self.b,navigation=nav)
                self.assertEqual(a,d);self.assertEqual(a.effective_budget,cap*128*192//65536);self.assertLessEqual(a.charged,a.effective_budget)
    def test_resource_shadow_exact_instance_override_never_grants_hidden_work(self):
        from .resource_shadow_feedback import ResourceShadowFeedback,HINT_ORIGIN,HINT_FEE
        from .structural_shadow_feedback import StructuralUtility
        h=self.h;owner='fit_owner_0';w=h.Map({'p':'T','o':'T'},(h.Role('rel','T','T',False),),(h.Fact('f','C','p','rel','o','src'),))
        q=GraphRequest(owner,w.version,'C',('rel',),subjects=('p',),expected_scope_version=w.scope_versions['C'])
        i=M.GraphIntent(q,'compatibility_interval','escrow_cover')
        groups={f'{part}_owner_{j}':part for part in ('fit','cal','gate','held') for j in range(2)}
        def collector():return ResourceShadowFeedback(self.b,groups,utility=StructuralUtility('compatibility_interval',2,16384),challenger='incremental_partition',resource_origin=HINT_ORIGIN)
        hint=M.ResourceHint(owner,w.version,0,256);object.__setattr__(hint,'limit',lambda *args:100000)
        c=collector()
        with patch.object(c,'_arm_structural',side_effect=AssertionError('zero caller resource must not dispatch')):
            r=c.observe_hint(w,i,cap=HINT_FEE,hint=hint)
        self.assertEqual((r.status,r.reason,r.charged,r.receipt),('refused','resource_budget_no_pair',2*HINT_FEE,None))
        for bad in (M.ResourceHint(Spoof(),w.version,256,0),M.ResourceHint(owner,Spoof(),256,0),Inflated(owner,w.version,256,0)):
            c=collector()
            with patch.object(c,'_arm_structural',side_effect=AssertionError('bad hint must not dispatch')):
                r=c.observe_hint(w,i,cap=1024,hint=bad)
            self.assertEqual(r.status,'refused');self.assertIsNone(r.receipt);self.assertLessEqual(r.charged,2048)
        c=collector()
        with patch.object(M.ResourceHint,'limit',return_value=100000),patch.object(c,'_arm_structural',side_effect=AssertionError('inflated cap must not dispatch')):
            r=c.observe_hint(w,i,cap=HINT_FEE,hint=M.ResourceHint(owner,w.version,256,0))
        self.assertEqual((r.status,r.reason,r.charged,r.receipt),('refused','foreign_or_invalid_resource_hint',2*HINT_FEE,None))
        # Valid exact hint still uses same cap math and canonical aggregate seal.
        c=collector();r=c.observe_hint(w,i,cap=100000,hint=M.ResourceHint(owner,w.version,128,64))
        self.assertEqual(r.status,'recorded');self.assertEqual(r.receipt.effective_cap,(100000-HINT_FEE)*128*192//65536);self.assertTrue(c.audit_receipt(r.receipt))
if __name__=='__main__':unittest.main()
