import os, unittest
try:
    from . import benchmark_completion_cost as b
except ImportError:
    import benchmark_completion_cost as b

class CompletionCostTests(unittest.TestCase):
    def test_nonmonotonic_and_censor(self):
        def rows(states):return [{'cap':c,'exact':x} for c,x in zip((64,96,128,192),states)]
        self.assertEqual(b.tail_cost(rows([False,True,False,True])),(96,192,1))
        self.assertEqual(b.tail_cost(rows([False,True,False,False])),(96,b.INF,1))
        self.assertEqual(b.tail_cost(rows([False]*4)),(b.INF,b.INF,0))
    def test_disjoint_groups(self):
        parts=[set(x) for x in b.SEEDS.values()]
        self.assertEqual(sum(map(len,parts)),len(set.union(*parts)))
    def test_finite_sample_calibration(self):
        self.assertEqual(b.quantile([1,2,3],.90),3)
        self.assertEqual(b.quantile([], .9),b.INF)
        # 8 independent owner groups cannot yield finite 90% conformal rank
        self.assertEqual(b.calibrate([], {})['upper90'],b.INF)
    @unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'pinned HKB core required')
    def test_actual_hkb_caps_and_determinism(self):
        h=b.load_actual(os.environ['GOA_HKB_CORE_PATH'])
        for i,f in enumerate((*b.FIT_FAMILIES,*b.NOVEL)):
            c=b.make_case(h,154903,i+50,f);version=c.world.version
            for cap in (64,128,512,1024):
                for method in b.METHODS:
                    z=b.run_policy(c,cap,method,{}, {'lower80_offset':0,'upper80_offset':0})
                    self.assertLessEqual(z['work'],cap);self.assertFalse(z['unsafe'])
                    self.assertEqual(z,b.run_policy(c,cap,method,{}, {'lower80_offset':0,'upper80_offset':0}))
                    if z['abstain']: self.assertEqual((z['status'],z['exact']),('unresolved',False))
            self.assertEqual(c.world.version,version)
    @unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'pinned HKB core required')
    def test_simple_bypass_no_predictor(self):
        h=b.load_actual(os.environ['GOA_HKB_CORE_PATH'])
        c=b.make_case(h,154907,1,'direct')
        native=b.run_policy(c,512,'native',{}, {})
        learned=b.run_policy(c,512,'learned_low',{}, {})
        self.assertTrue(native['exact']);self.assertEqual(native,learned)

if __name__=='__main__':unittest.main()
