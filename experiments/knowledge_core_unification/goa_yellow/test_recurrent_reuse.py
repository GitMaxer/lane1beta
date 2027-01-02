import os,unittest
try:
    from .benchmark_recurrent_reuse import *
    from .benchmark_recurrent_reuse import _PrivateDepthState,_ISSUER
except ImportError:
    from benchmark_recurrent_reuse import *
    from benchmark_recurrent_reuse import _PrivateDepthState,_ISSUER

@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'actual pinned HKB required')
class RecurrentReuseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.h=load_core(os.environ['GOA_HKB_CORE_PATH']);cls.b=bind_hkb_read(cls.h.read)
    def test_exact_public_sequence_stage_parity(self):
        for g in (0,1,2,3):
            ep=make(self.b,self.h,361101,g,98304,'fit');w,i,n,menu,_=ep.qcase;offers=(DepthOffer(1,'greedy',20000),DepthOffer(3,'bounded_exact',32000));native=clarify_depth_sequence(self.b,w,i,n,menu=menu,offers=offers,total_work_units=52000)
            local=_PrivateDepthState(_ISSUER,self.b,ep);stages=tuple(local.advance(x) for x in offers)
            self.assertEqual(stages,native.stages);self.assertEqual(sum(s.work for s in stages),native.work_units)
    def test_actual_reuse_across_interleaved_other_intent(self):
        ep=make(self.b,self.h,361101,0,98304,'fit');rt=ReusedRuntime(self.b,ep);rt.action('Q',20000,False);parts=rt._qstate.parts
        self.assertIsNotNone(parts);rt.action('E',4096,False);rt.action('Q',32000,True)
        self.assertIs(rt._qstate.parts,parts);self.assertEqual(rt.reused_menu,1);self.assertTrue(rt.state['Q'].valid);self.assertLessEqual(rt.work,ep.cap)
    def test_actual_pooled_controls_and_fresh_evidence(self):
        ep=make(self.b,self.h,361102,1,24576,'fit');versions=(ep.qcase[0].version,ep.ecase[0].version,ep.scase[0].version)
        for p in STATIC:
            r=run_policy(self.b,ep,p);self.assertLessEqual(r['work'],ep.cap);self.assertTrue(0<=r['quality']<=3000);self.assertEqual(r['unsafe'],0)
        self.assertEqual(versions,(ep.qcase[0].version,ep.ecase[0].version,ep.scase[0].version))
    def test_shared_actual_oracle_upper_bound(self):
        ep=make(self.b,self.h,361103,2,49152,'fit');r,labels,cost=shared_oracle(self.b,ep);self.assertGreater(cost,0);self.assertGreater(len(labels),0)
        self.assertGreaterEqual(r['quality'],run_policy(self.b,ep,'shared_recur_esq')['quality']);self.assertGreaterEqual(r['quality'],run_policy(self.b,ep,'shared_recur_sqe')['quality'])

if __name__=='__main__':unittest.main()
