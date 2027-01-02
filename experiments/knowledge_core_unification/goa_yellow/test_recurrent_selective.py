import os,unittest,random
from collections import Counter
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0,str(_Path(__file__).resolve().parent))
try:
    from benchmark_recurrent_selective import *
finally:
    _sys.path.pop(0)
class SelectiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=load_core(os.environ['GOA_HKB_CORE_PATH']);cls.b=bind_hkb_read(cls.h.read)
    def test_actual_all_feature_paths(self):
        for fam,seed in zip(FAMILIES,(865111,865129,865151,865181)):
            w,p,q,ls,rm=fixture(self.h,seed,fam,True);st=Counter();before=w.version
            n=state(self.b,w,p,q,ls,rm,2,st,vocabulary(True),seed)
            self.assertEqual(before,w.version)
            self.assertGreater(st['reveals'],0)
            for k in (1,2):
                oracle=play(n,'oracle_free',k,seed)
                for m in STATIC:
                    z=play(n,m,k,seed);self.assertLessEqual(z['quality'],oracle['quality']);self.assertLessEqual(z['work'],(k+1)*STATE_CAP+k*ACTION_FEE)
            self.assertEqual(st['overlay_calls'],st['overlay_complete'])
    def test_low_cap_no_feature_authority(self):
        w,p,q,ls,rm=fixture(self.h,865211,'bridge',False)
        z=read_mode(self.b,w,q,ls,'cheap');offers=tuple(x for x in z['keys'] if len(p.lookup(S,x[0],x[1]))==1 and p.lookup(S,x[0],x[1])[0].key in rm)
        for cap in (0,1,7,32):
            a=acquire(self.b,w,q,ls,offers,vocabulary(False),(0,),cap,Counter())
            self.assertFalse(a['complete']);self.assertFalse(a['ranges']);self.assertLessEqual(a['work'],cap)
if __name__=='__main__':unittest.main()
