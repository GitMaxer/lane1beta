import os,unittest
from .benchmark_recurrent_both import *
from .benchmark_recurrent_both import _PrivateEvidenceState,_TOKEN
@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'actual pinned HKB required')
class BothTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=load_core(os.environ['GOA_HKB_CORE_PATH']);cls.b=bind_hkb_read(cls.h.read)
    def test_public_evidence_stage_parity(self):
        for g in range(4):
            ep=make(self.b,self.h,363101,g,98304,'fit');w,laws,q,kw,_,_=ep.ecase
            offers=(EvidenceOffer('frontier',4096),EvidenceOffer('frontier',16000))
            public=plan_evidence_sequence(self.b,w,q,pin=kw['pin'],laws=laws,offers=offers,total_work_units=20096)
            state=_PrivateEvidenceState(_TOKEN,self.b,ep);actual=[]
            for o in offers:
                s=state.advance(o.budget);actual.append(s)
                if s.qualified or s.status=='refused':break
            self.assertEqual(tuple(actual),public.stages)
    def test_interleaving_and_pooled_cap(self):
        ep=make(self.b,self.h,363101,2,98304,'fit');rt=BothRuntime(self.b,ep)
        rt.action('Q',20000,False);parts=rt._qstate.parts
        rt.action('E',4096,False);catalog=rt._estate.catalog
        rt.action('S',4096,False);rt.action('Q',32000,True);rt.action('E',16000,True)
        self.assertIs(rt._estate.catalog,catalog);self.assertIs(rt._qstate.parts,parts)
        self.assertLessEqual(rt.work,ep.cap)
    def test_stale_no_reuse(self):
        ep=make(self.b,self.h,363101,2,98304,'fit');s=_PrivateEvidenceState(_TOKEN,self.b,ep)
        s.advance(4096);s.w=s.w.revise(retract=(s.w.facts[0].key,));next=s.advance(16000)
        self.assertFalse(next.qualified);self.assertEqual(next.status,'refused')
    def test_tiny_pin_is_bounded_and_no_catalog_created(self):
        ep=make(self.b,self.h,363101,2,98304,'fit');rt=BothRuntime(self.b,ep)
        rt.action('E',1,False)
        self.assertEqual(rt.work,1);self.assertFalse(rt.pin_paid);self.assertIsNone(rt._estate.catalog)
    def test_all_controls_have_real_budget(self):
        ep=make(self.b,self.h,363102,1,24576,'fit')
        for p in STATIC:
            r=policy_run(self.b,ep,p);self.assertLessEqual(r['work'],ep.cap);self.assertTrue(0<=r['quality']<=3000);self.assertEqual(r['unsafe'],0)
if __name__=='__main__':unittest.main()
