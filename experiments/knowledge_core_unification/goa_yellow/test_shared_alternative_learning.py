import os,unittest
try:
    from .benchmark_shared_logical_alternatives import *
except ImportError:
    from benchmark_shared_logical_alternatives import *

@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'actual pinned HKB required')
class SharedAlternativeLearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.h=load_core(os.environ['GOA_HKB_CORE_PATH']);cls.b=bind_hkb_read(cls.h.read)
    def test_feature_no_hidden_outcome(self):
        c=make(self.b,self.h,341101,'recursive',4);k=feature(c,8192)
        changed=(*c[:5],{'fake':'unseen'},('fake',))
        self.assertEqual(feature(changed,8192),k)
    def test_actual_matched_cap_fee(self):
        c=make(self.b,self.h,341102,'flat_union',4)
        for p in POLICIES:
            for cap in (0,128,4096,32768):
                r=debit_run(self.b,c,cap,p);self.assertLessEqual(r['work'],cap);self.assertEqual(r['model_fee'],min(FEE,cap))
    def test_full_real_shared_gain_and_independent_group(self):
        c=make(self.b,self.h,341102,'nested',4);d=make(self.b,self.h,342001,'nested',4)
        self.assertNotEqual(c[0].version,d[0].version)
        a=arm(self.b,c,131072,'sequential');z=arm(self.b,c,131072,'shared_sequential')
        self.assertEqual(a['qualified'],z['qualified']);self.assertEqual(a['invariant'],z['invariant']);self.assertLess(z['work'],a['work']);self.assertGreater(z['declaration_work'],0)

if __name__=='__main__':unittest.main()
