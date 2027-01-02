import os,unittest
from dataclasses import replace
try:
    from .right_recursive_continuation import issue_right_continuation,RightRecursiveContinuation
    from .benchmark_right_continuation import world_case,load_core,FULL,CB,S
    from .regular_recursive import regular_recursive,verify_regular
    from .benchmark_recursive_reasoning import fixture,oracle
    from .hkb_direct import bind_hkb_read
    from .law_catalog import caller_catalog_pin
    from .benchmark_proofs_hkb import OWNER
except ImportError:
    from right_recursive_continuation import issue_right_continuation,RightRecursiveContinuation
    from benchmark_right_continuation import world_case,load_core,FULL,CB,S
    from recursive_snapshot.regular_recursive import regular_recursive,verify_regular
    from recursive_snapshot.benchmark_recursive_reasoning import fixture,oracle
    from recursive_snapshot.hkb_direct import bind_hkb_read
    from recursive_snapshot.law_catalog import caller_catalog_pin
    from recursive_snapshot.benchmark_proofs_hkb import OWNER

@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'pinned HKB core required')
class RightContinuationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=load_core(os.environ['GOA_HKB_CORE_PATH']);cls.binding=bind_hkb_read(cls.h.read)
    def create(self,f='branch',n=27,cap=65536):
        w,q,laws,pin,pc,expect=world_case(self.binding,self.h,285103,f,n);t=object()
        issue=issue_right_continuation(self.binding,w,pin,q,laws,token=t,total_work_units=cap,
                           admission_budget=cap//2,verification_reserve=cap*2//5,budget=FULL,catalog_budget=CB)
        self.assertIsNotNone(issue.session)
        return w,q,laws,pin,t,issue
    def test_exact_generator_parity_tiny_chunks(self):
        for f in ('chain','cycle','branch','guarded','narrow_right','empty_seed'):
            w,q,laws,pin,t,issue=self.create(f)
            s=issue.session;total=issue.work
            for cap in (8,9,16,24,64,100,128,256,512):
                z=s.advance(w,token=t,budget=cap)
                self.assertIsNone(z.result);total+=z.stage_work;self.assertEqual(z.total_work,total)
            z=s.advance_final(w,token=t,budget=65536)
            self.assertTrue(z.complete,f)
            old=regular_recursive(self.binding,w,pin,q,laws,budget=FULL,catalog_budget=CB)
            self.assertEqual(z.result,old,f)
            self.assertEqual(z.result.certificate,old.certificate)
            self.assertTrue(verify_regular(self.binding,w,laws,z.result,pin=pin,query=q,budget=FULL,catalog_budget=CB).ok)
    def test_full_read_still_hypothesis_until_final(self):
        w,q,laws,pin,t,issue=self.create('chain',9)
        s=issue.session;z=s.advance(w,token=t,budget=32768)
        self.assertTrue(z.ready_for_final);self.assertFalse(z.complete);self.assertIsNone(z.result)
        z=s.advance_final(w,token=t,budget=16)
        self.assertFalse(z.complete);self.assertIsNone(z.result)
        z=s.advance_final(w,token=t,budget=65536)
        self.assertTrue(z.complete)
    def test_reserve_and_repeated_tiny_stages(self):
        w,q,laws,pin,t,issue=self.create('branch',65,cap=8192);s=issue.session;reserve=8192*2//5
        for _ in range(600):
            z=s.advance(w,token=t,budget=8)
            self.assertLessEqual(z.total_work,8192-reserve)
            self.assertIsNone(z.result)
        self.assertLessEqual(z.total_work,8192-reserve)
        f=s.advance_final(w,token=t,budget=8192)
        self.assertLessEqual(f.total_work,8192)
        if not f.complete:self.assertIsNone(f.result)
    def test_foreign_token_and_revised_map_refuse(self):
        w,q,laws,pin,t,issue=self.create();s=issue.session
        z=s.advance(w,token=t,budget=512)
        bad=s.advance(w,token=object(),budget=32);self.assertEqual(bad.status,'refused')
        changed=w.revise(retract=(w.facts[0].key,))
        bad=s.advance(changed,token=t,budget=32);self.assertEqual(bad.status,'refused')
        self.assertEqual(s.advance(w,token=t,budget=32).status,'refused')
    def test_stale_catalog_omission_ineligible_and_guard_conflict(self):
        def issue(w,q,laws,pin=None):
            if pin is None:pin,_=caller_catalog_pin(self.binding,w,laws,owner=OWNER,context=S,budget=CB)
            return issue_right_continuation(self.binding,w,pin,q,laws,token=object(),total_work_units=65536,
                admission_budget=32768,verification_reserve=16384,budget=FULL,catalog_budget=CB)
        w,q,laws=fixture(self.h,6,[(0,1)],direction='right',stale=True)
        self.assertIsNone(issue(w,q,laws).session)
        w,q,laws=fixture(self.h,6,[(0,1)],direction='right');pin,_=caller_catalog_pin(self.binding,w,laws,owner=OWNER,context=S,budget=CB)
        self.assertIsNone(issue(w,q,laws[:-1],pin).session)
        w,q,laws=fixture(self.h,6,[(0,1)],direction='left')
        z=issue(w,q,laws);self.assertEqual(z.status,'ineligible');self.assertIsNone(z.session)
        w,q,laws=fixture(self.h,6,[(0,1)],direction='right',guarded=True,guards=[(0,'yes'),(0,'no')])
        pin,_=caller_catalog_pin(self.binding,w,laws,owner=OWNER,context=S,budget=CB);t=object()
        z=issue_right_continuation(self.binding,w,pin,q,laws,token=t,total_work_units=65536,admission_budget=32768,
                   verification_reserve=16384,budget=FULL,catalog_budget=CB)
        self.assertIsNotNone(z.session)
        r=z.session.advance_final(w,token=t,budget=65536);self.assertFalse(r.complete);self.assertIsNone(r.result)
    def test_forged_result_not_accepted_by_independent_verifier(self):
        w,q,laws,pin,t,issue=self.create('chain',9);s=issue.session
        z=s.advance_final(w,token=t,budget=65536);self.assertTrue(z.complete)
        bad=replace(z.result,values=z.result.values[:-1])
        self.assertFalse(verify_regular(self.binding,w,laws,bad,pin=pin,query=q,budget=FULL,catalog_budget=CB).ok)
        with self.assertRaises(TypeError):s.advance(w,token=t,budget=10,state=bad)
        with self.assertRaises(ValueError):RightRecursiveContinuation(object(),None,self.binding,w,pin,q,laws,t,10,0,0,FULL,CB)

if __name__=='__main__':unittest.main()
