import os,unittest
try:
    from . import benchmark_nested_portfolio_learning as b
except ImportError:
    import benchmark_nested_portfolio_learning as b

class NestedPortfolioTests(unittest.TestCase):
    def test_strict_paired_support_and_no_regression(self):
        def r(ok,work):return b.Receipt(ok,ok,ok,'fact' if ok else 'unresolved',work,False,work,0,0)
        key=(1,2,0,1,True,0)
        safe=[(key,str(i%3),r(True,100),r(True,80)) for i in range(24)]
        fail=list(safe);fail[-1]=(key,'2',r(True,100),r(False,80))
        self.assertIn(key,b.table_fit(safe,safe)[0])
        self.assertNotIn(key,b.table_fit(safe,fail)[0])
        one=[(key,'one',r(True,100),r(True,80))]*100
        self.assertNotIn(key,b.table_fit(one,one)[0])
    def test_disjoint_groups(self):
        parts=[set(x) for x in b.SEEDS.values()]
        self.assertEqual(len(set.union(*parts)),sum(map(len,parts)))
    @unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'pinned HKB core required')
    def test_declared_guard_compatibility(self):
        h=b.load_core(os.environ['GOA_HKB_CORE_PATH'])
        w,q,laws=b.variant(h,201101,'mutual',4,2,False)
        s=b.declaration_shape(laws)
        self.assertGreater(s.shared,0);self.assertEqual(s.compatible,0)
        self.assertFalse(b.static_mode('shape_any',s))
        w,q,laws=b.variant(h,201103,'shared',4,3,False)
        s=b.declaration_shape(laws)
        self.assertTrue(b.static_mode('shape_any',s))
    @unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'pinned HKB core required')
    def test_actual_exact_replay_and_caps(self):
        h=b.load_core(os.environ['GOA_HKB_CORE_PATH'])
        for family in ('shared','disjoint','short_shared','inner_shared','guard_sparse','mutual','sparse_shared','conflicting'):
            w,q,laws=b.variant(h,201107,family,4,3,True);expect=b.oracle(w,q,laws);c=(w,q,laws,expect);version=w.version
            for cap in (4096,65536):
                for mode in (False,True):
                    r=b.solve(c,mode,cap)
                    self.assertLessEqual(r.work,cap);self.assertFalse(r.unsafe)
                    if cap==65536:self.assertTrue(r.exact)
                    if r.verified:self.assertGreater(r.replay_work,0)
            self.assertEqual(w.version,version)
    @unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'pinned HKB core required')
    def test_empty_model_no_fee_and_replay_determinism(self):
        h=b.load_core(os.environ['GOA_HKB_CORE_PATH'])
        ep=next(b.workloads(h,'fit'));cache={}
        anchor=b.baseline_run(ep,'shape_any',cache)
        out,sw,reset=b.run_online(ep,'shape_any',set(),'compiled',cache)
        self.assertEqual(anchor,out);self.assertEqual((sw,reset),(0,0))
        a=b.run_online(ep,'shape_any',set(),'online_reset',cache)
        z=b.run_online(ep,'shape_any',set(),'online_reset',cache)
        self.assertEqual(a,z)

if __name__=='__main__':unittest.main()
