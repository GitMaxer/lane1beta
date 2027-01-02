import os,unittest
try:
    from . import benchmark_navigation_routing as b
except ImportError:
    import benchmark_navigation_routing as b

class NavigationRoutingTests(unittest.TestCase):
    def test_partitions(self):
        parts=[set(x) for x in b.SEEDS.values()]
        self.assertEqual(len(set.union(*parts)),sum(map(len,parts)))
    def test_model_actual_reward_and_bounded_selection(self):
        key=(1,2,False,False,4,0,0,'alternatives_incomplete',2)
        table,w=b.train([(key,{'local':(.1,.2),'deep':(.8,.3),'stop':(0,.01)})]*12)
        self.assertGreater(w,0)
        local,fee1=b.predict(key,'local',table,True)
        deep,fee2=b.predict(key,'deep',table,True)
        self.assertGreater(deep,local);self.assertLessEqual(max(fee1,fee2),12)
    @unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'pinned HKB core required')
    def test_actual_hkb_ambiguity_and_caps(self):
        h=b.load_actual(os.environ['GOA_HKB_CORE_PATH'])
        for family in (*b.FAMILIES,*b.NOVEL):
            seed=b.SEEDS['held'][0] if family in b.NOVEL else b.SEEDS['fit'][0]
            c=b.fixture(h,seed,family);version=c.world.version;o=b.oracle(c)
            for cap in (512,2048):
                for m in (*b.STATIC,*b.LEARNED):
                    x=b.run_policy(c,o,cap,m,{})
                    self.assertLessEqual(x['work'],cap);self.assertEqual(x['unsafe'],0)
                    self.assertEqual(x,b.run_policy(c,o,cap,m,{}))
            self.assertEqual(c.world.version,version)
    @unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'pinned HKB core required')
    def test_late_collision_cannot_be_invariant(self):
        h=b.load_actual(os.environ['GOA_HKB_CORE_PATH'])
        c=b.fixture(h,b.SEEDS['held'][0],'late_collision');o=b.oracle(c)
        self.assertEqual(o.status,'ambiguous')
        r=b.operate(c,'local',4096)
        self.assertFalse(r.selected_batch_complete);self.assertFalse(r.invariant_values)
        full=b.operate(c,'deep',4096)
        self.assertEqual(full.status,'ambiguous');self.assertFalse(full.identity_verified)
        self.assertEqual(b.score(c,o,full)['exact'],1)
    @unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'pinned HKB core required')
    def test_rotated_owner_coordinate(self):
        h=b.load_actual(os.environ['GOA_HKB_CORE_PATH'])
        c=b.fixture(h,b.SEEDS['held'][1],'near_tie')
        self.assertGreater(sum(abs(x)>1e-12 for x in c.intent.request.cue),60)
        o=b.oracle(c);r=b.operate(c,'deep',4096);self.assertEqual(b.score(c,o,r)['unsafe'],0)

if __name__=='__main__':unittest.main()
