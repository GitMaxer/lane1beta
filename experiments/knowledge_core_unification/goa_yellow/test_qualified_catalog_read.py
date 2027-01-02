import os
import unittest
from .benchmark_pipeline import load_actual
from .hkb_direct import bind_hkb_read
from .proofs import Query
from .law_catalog import caller_catalog_pin,issue_law_catalog
from .qualified_catalog_read import read_qualified_catalog
from .cognitive_menu import dispatch,NestedIntent,GraphIntent,ResourceHint
from .extraction import GraphRequest

@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'requires exact pinned HKB core')
class TestQualifiedCatalog(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=load_actual(os.environ['GOA_HKB_CORE_PATH']);cls.binding=bind_hkb_read(cls.h.read)
    def fixture(self,competitor=False):
        h=self.h
        w=h.Map({x:'T' for x in ('a','b','c','d')},tuple(h.Role(r,'T','T') for r in ('x','y','z','mid','head')),
          (h.Fact('x','C','a','x','b','s1'),h.Fact('y','C','b','y','c','s2'),h.Fact('z','C','a','z','d','s3')))
        laws=(h.Law('inner',('x','y'),'mid'),h.Law('outer',('mid',),'head'))
        if competitor:laws+=(h.Law('competitor',('z',),'head'),)
        pin,_=caller_catalog_pin(self.binding,w,laws,owner='owner',context='C')
        cat=issue_law_catalog(self.binding,w,laws,pin).catalog
        return w,laws,pin,cat,Query('a','head')
    def test_exact_qualification_and_bounded_dispatch(self):
        w,laws,pin,cat,q=self.fixture()
        intent=NestedIntent(pin,cat,laws,q,True)
        x=dispatch(w,intent,budget=4096,hkb_binding=self.binding)
        self.assertEqual(x.status,'conditional_derived')
        self.assertTrue(x.result.selection_verification.ok)
        self.assertTrue(x.result.witness_verification.ok)
        self.assertTrue(x.result.replay_verified)
        self.assertEqual(tuple(v.object for v in x.result.qualified_values),('c',))
        self.assertFalse(x.execution_permitted or x.result.write_permitted)
        self.assertEqual(x.charged,x.result.work_units)
        at=dispatch(w,intent,budget=x.charged,hkb_binding=self.binding)
        self.assertEqual(at.status,'conditional_derived')
        for cap in (0,1,16,64,128,x.charged-1):
            fail=dispatch(w,intent,budget=cap,hkb_binding=self.binding)
            self.assertLessEqual(fail.charged,cap)
            self.assertNotEqual(fail.status,'conditional_derived')
            self.assertFalse(fail.result.qualified_values)
        self.assertEqual(dispatch(w,intent,budget=4096).status,'refused')
        self.assertLessEqual(dispatch(w,intent,budget=4096,hkb_binding=self.binding,
             resources=ResourceHint('owner',w.version,0,0)).charged,0)
    def test_missing_competitor_and_snapshot_fail_closed(self):
        w,laws,pin,cat,q=self.fixture()
        omitted=dispatch(w,NestedIntent(pin,cat,laws[:-1],q),budget=4096,hkb_binding=self.binding)
        self.assertEqual(omitted.status,'unqualified')
        self.assertFalse(omitted.result.qualified_values)
        self.assertFalse(omitted.result.selection_verification.ok)
        changed=w.revise(retract=('x',))
        self.assertEqual(dispatch(changed,NestedIntent(pin,cat,laws,q),budget=4096,hkb_binding=self.binding).status,'refused')
        w,laws,pin,cat,q=self.fixture(True)
        r=dispatch(w,NestedIntent(pin,cat,laws,q),budget=4096,hkb_binding=self.binding)
        self.assertEqual(r.status,'unqualified')
        self.assertEqual(r.result.read.nested.status,'refused')
        self.assertFalse(r.result.qualified_values)
    def test_interval_semantics_and_budget(self):
        h=self.h;n=12;w=h.Map({'a':'T',**{f'b{i}':'T' for i in range(n)}},
              (h.Role('r','T','T',False),),tuple(h.Fact(f'f{i:03d}','C','a','r',f'b{i}','same') for i in range(n)))
        req=GraphRequest('owner',w.version,'C',('r',),subjects=('a',),expected_scope_version=w.scope_versions['C'])
        for cap in (0,32,128,512,1024,4096,32768):
            x=dispatch(w,GraphIntent(req,'compatibility_interval','escrow_cover'),budget=cap,build_mode='view_selected')
            self.assertLessEqual(x.charged,cap)
            self.assertFalse(x.execution_permitted)
            if x.status=='compatibility_interval':
                self.assertTrue(x.result.ok)
                self.assertLessEqual(x.result.audit.lower,n)
                self.assertGreaterEqual(x.result.audit.upper,n)
                self.assertEqual(x.independently_certified,x.result.audit.lower==x.result.audit.upper)
        self.assertEqual(x.status,'compatibility_interval')
        self.assertTrue(x.independently_certified)
