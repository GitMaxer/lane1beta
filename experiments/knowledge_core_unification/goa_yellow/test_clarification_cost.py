import os,unittest
from types import SimpleNamespace
from .benchmark_clarification_cost import *

def tiny(owner,target):
    return SimpleNamespace(owner=owner,target=target,nav=SimpleNamespace(candidates=tuple(range(24))),menu=tuple(SimpleNamespace(source_group=None) for _ in range(6)),depth=2)
class CalibrationTests(unittest.TestCase):
    def test_group_level_censoring_and_rank(self):
        rows=[tiny(j,10000 if j<22 else None) for j in range(24)]
        model,scale,_=fit(rows);cal,_=calibrate(rows,model,scale)
        for m in ('shape','model'):
            z=cal[m]['compact'];self.assertEqual(z['groups'],24);self.assertEqual(z['rank'],23);self.assertEqual(z['censored_groups'],2);self.assertIsNone(z['offset'])
            self.assertEqual(upper(rows[0],m,model,scale,cal),(None,0))
    def test_not_row_independent(self):
        rows=[tiny(1,10000) for _ in range(1000)]
        model,scale,_=fit(rows);cal,_=calibrate(rows,model,scale)
        self.assertEqual(cal['model']['compact']['groups'],1);self.assertIsNone(cal['model']['compact']['offset'])
@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'actual pinned HKB required')
class ActualCost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=load_core(os.environ['GOA_HKB_CORE_PATH']);cls.b=bind_hkb_read(cls.h.read)
    def test_reference_cost_exact_replay(self):
        c=fixture(self.h,369101,'mixed',0,'fit');t,w,_=execute(self.b,c,REF);self.assertIsNotNone(t)
        t2,w2,_=execute(self.b,c,w);self.assertEqual(t,t2);self.assertEqual(w,w2)
        t3,w3,_=execute(self.b,c,1);self.assertIsNone(t3);self.assertLessEqual(w3,1)
    def test_actual_pool_hard_cap_including_features(self):
        rr=[fixture(self.h,369101,k,g,'fit') for g,k in enumerate(FAMILIES)]
        for c in rr:
            t,w,_=execute(self.b,c,REF);c.target=w if t else None;c.ref_tree=t
        model,scale,_=fit(rr);cal={'shape':{'compact':{'offset':0.1},'extended':{'offset':None}},'model':{'compact':{'offset':0.1},'extended':{'offset':None}}}
        for m in METHODS:
            z=pooled(self.b,rr,m,65536,model,scale,cal);self.assertLessEqual(z['work'],65536);self.assertEqual(z['work'],z.get('feature_work',0)+z.get('operation_work',0));self.assertEqual(z['queries'],len(rr))
            self.assertEqual(z['not_qualified']+z.get('qualified',0),len(rr))
    def test_no_hidden_fact_features(self):
        c=fixture(self.h,369101,'mixed',0,'fit')
        f=features(c);s=shape(c);c.w=None;c.truth=-1;c.target=100
        self.assertEqual(features(c),f);self.assertEqual(shape(c),s)
if __name__=='__main__':unittest.main()
