import os,unittest
try:
    from . import benchmark_continuation_learning as b
except ImportError:
    import benchmark_continuation_learning as b

class ContinuationLearningTests(unittest.TestCase):
    def test_owner_group_support_not_row_count(self):
        k=(1,False,1,1,0,0,0,'unresolved',1,2)
        table,w=b.train([('single',k,1.,10)]*100)
        self.assertEqual(b.predict(k,table,False),-1.)
        table,w=b.train([(str(i%3),k,1.,10) for i in range(12)])
        self.assertEqual(b.predict(k,table,False),.1)
    def test_disjoint_seeds(self):
        parts=[set(x) for x in b.SEEDS.values()]
        self.assertEqual(sum(map(len,parts)),len(set.union(*parts)))
    @unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'pinned HKB core required')
    def test_actual_replay_and_caps(self):
        h=b.load_actual(os.environ['GOA_HKB_CORE_PATH']);binding=b.bind_hkb_read(h.read)
        cases=b.workload(h,189103,1,'held');versions=[c.world.version for c in cases]
        s=b.state(binding,cases[0],4096)
        b.step(s,512);b.step(s,1024)
        t,w=b.replay(binding,s,4096);self.assertEqual(t.result,s.result)
        for method in (*b.STATIC,*b.MODELS):
            a=b.run_policy(binding,cases,1024,method,{})
            z=b.run_policy(binding,cases,1024,method,{})
            self.assertEqual(a,z);self.assertLessEqual(a['work'],1024);self.assertFalse(a['unsafe'])
            self.assertEqual(len(a['intent_scores']),3)
        self.assertEqual(versions,[c.world.version for c in cases])
    @unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'pinned HKB core required')
    def test_new_collision_families_fail_closed(self):
        h=b.load_actual(os.environ['GOA_HKB_CORE_PATH']);binding=b.bind_hkb_read(h.read)
        for f in ('late_active_clash','same_value_late_missing','dense_duplicate_source','unknown_active'):
            c=b.new_fixture(h,189107,f)
            s=b.state(binding,c,4096);b.step(s,512);b.step(s,1024);b.step(s,2048)
            self.assertFalse(s.result.identity_verified or s.result.execution_permitted)
            self.assertEqual(b.result_score(s)['unsafe'],0)

if __name__=='__main__':unittest.main()
