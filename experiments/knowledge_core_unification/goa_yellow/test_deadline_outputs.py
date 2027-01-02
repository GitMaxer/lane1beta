import os,unittest
from .benchmark_deadline_outputs import *
from .benchmark_deadline_outputs import _Evidence,_TOKEN
@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'actual pinned HKB required')
class DeadlineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=load_core(os.environ['GOA_HKB_CORE_PATH']);cls.b=bind_hkb_read(cls.h.read)
    def test_explicit_source_frontier_public_parity(self):
        for g in range(4):
            ep=make(self.b,self.h,365101,g,98304,'fit');w,laws,q,kw,_,_=ep.ecase
            offers=(EvidenceOffer('source',8192),EvidenceOffer('frontier',16000))
            public=plan_evidence_sequence(self.b,w,q,pin=kw['pin'],laws=laws,offers=offers,total_work_units=24192)
            s=_Evidence(_TOKEN,self.b,ep);a=s.source_stage(8192);actual=(a,) if a.status=='refused' else (a,s.advance(16000))
            self.assertEqual(actual,public.stages)
    def test_all_policies_deadlines_and_cost(self):
        ep=make(self.b,self.h,365103,2,49152,'fit');rr={r.key:r for r in requests(ep)}
        for p in POLICIES:
            out=run_policy(self.b,ep,p);self.assertEqual(set(out['per_output']),set(IDS));self.assertLessEqual(out['work'],ep.cap)
            for k,(qualified,partial,cost,start,end,_) in out['per_output'].items():
                self.assertEqual(end-start,cost);self.assertLessEqual(cost,rr[k].max_work)
                if qualified or partial:self.assertLessEqual(end,rr[k].deadline)
    def test_expired_output_not_reused_as_current(self):
        ep=make(self.b,self.h,365101,0,49152,'fit');rt=DeadlineRuntime(self.b,ep);rt.submit('S1');rt.charge(max(0,rt.req['S2'].deadline-rt.work));rt.submit('S2')
        self.assertFalse(rt.results['S2'][0] or rt.results['S2'][1]);self.assertEqual(rt.results['S2'][2],0)
    def test_order_and_no_unrequested_reward(self):
        self.assertEqual(len(ORDERS),90)
        ep=make(self.b,self.h,365101,0,49152,'fit');rt=DeadlineRuntime(self.b,ep)
        with self.assertRaises(ValueError):rt.submit('E2')
        rt.submit('E1');self.assertEqual(set(rt.results),{'E1'});self.assertLessEqual(rt.report()['qualified'],1)
if __name__=='__main__':unittest.main()
