import os,unittest
from dataclasses import replace
try:
    from .benchmark_recurrent_diagnostics import *
except ImportError:
    from benchmark_recurrent_diagnostics import *

@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'actual pinned HKB required')
class RecurrentDiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.h=load_core(os.environ['GOA_HKB_CORE_PATH']);cls.b=bind_hkb_read(cls.h.read)
    def test_actual_same_current_structural_continuation(self):
        ep=make(self.b,self.h,351101,1,49152,'fit');rt=Runtime(self.b,ep);rt.action('S',4096,False);s=rt.ssession
        self.assertIsNotNone(s);before=rt.state['S'].quality;used=rt.work
        rt.action('S',8192,True);self.assertIs(rt.ssession,s);self.assertGreaterEqual(rt.state['S'].quality,before);self.assertGreater(rt.work,used);self.assertLessEqual(rt.work,ep.cap)
    def test_actual_pooled_controls_no_authority(self):
        ep=make(self.b,self.h,351102,1,24576,'fit');versions=(ep.qcase[0].version,ep.ecase[0].version,ep.scase[0].version)
        for p in (*STATIC,'learned'):
            r=online(self.b,ep,p,{});self.assertLessEqual(r['work'],ep.cap);self.assertEqual(r['unsafe'],0);self.assertTrue(0<=r['quality']<=3000)
        self.assertEqual(versions,(ep.qcase[0].version,ep.ecase[0].version,ep.scase[0].version))
    def test_features_no_hidden_fixture_family(self):
        ep=make(self.b,self.h,351102,0,49152,'fit');a=Runtime(self.b,ep);b=Runtime(self.b,replace(ep,owner=999,group=3));self.assertEqual(a.key('Q'),b.key('Q'))
    def test_actual_exhaustive_order_oracle_upper_bound(self):
        ep=make(self.b,self.h,351103,0,49152,'fit');r,labels,cost=oracle_orders(self.b,ep);self.assertGreater(cost,0);self.assertGreater(len(labels),0)
        self.assertGreaterEqual(r['quality'],online(self.b,ep,'recur_esq')['quality']);self.assertGreaterEqual(r['quality'],online(self.b,ep,'recur_sqe')['quality'])

if __name__=='__main__':unittest.main()
