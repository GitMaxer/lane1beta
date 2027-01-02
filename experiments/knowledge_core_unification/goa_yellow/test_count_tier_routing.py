import os,unittest
from dataclasses import replace
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0,str(_Path(__file__).resolve().parent))
try:
    from benchmark_count_tier_routing import *
finally:
    _sys.path.pop(0)
class CountTierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=load_core(os.environ['GOA_HKB_CORE_PATH']);cls.b=bind_hkb_read(cls.h.read)
    def test_partial_and_stale_probe_refused(self):
        w,p,c,o=group_fixture(self.h,885100,4,'k4','duplicate_classes')
        for cap in (0,1,7,32):
            z=probe(self.b,w,p,c,cap);self.assertFalse(z['ok']);self.assertLessEqual(z['work'],cap);self.assertNotIn('allowed',z)
        old=replace(p,generation='stale')
        self.assertFalse(probe(self.b,w,old,c)['ok'])
    def test_actual_equal_count_on_sample_selected(self):
        for j,g in enumerate(('sparse','complete','duplicate_filtered','conflict')):
            w,p,c,o=group_fixture(self.h,885200+j,4,'k4',g);i=CutsetIntent(p,c,o);f=probe(self.b,w,p,c)
            self.assertTrue(f['ok']);self.assertLessEqual(f['work'],4096)
            truth,slots,*_=raw_count(w,p,CutsetBudget().tree.pattern.max_patterns)
            fee=f['work']+6
            for m in METHODS:
                z=solve(self.b,w,i,m,131072,fee,truth,slots);self.assertTrue(z['ok'])
            self.assertIn(probe_method(f),METHODS)
if __name__=='__main__':unittest.main()
