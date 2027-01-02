import os,unittest
from dataclasses import replace
try:
    from . import benchmark_incremental_interval_learning as b
    from .interval_budget_frontier import _frontier_from_verified_step,IntervalUtility
except ImportError:
    import benchmark_incremental_interval_learning as b
    from interval_budget_frontier import _frontier_from_verified_step,IntervalUtility

class IncrementalIntervalLearningTests(unittest.TestCase):
    def test_group_support(self):
        k=(1,1,True,2,0,2,1,1);acts={'mid16':(.5,.2)}
        tab,w=b.train([('one',k,acts)]*100)
        self.assertEqual(b.predict(k,'mid16',tab,False),-1.)
        tab,w=b.train([(str(i%3),k,acts) for i in range(12)])
        self.assertAlmostEqual(b.predict(k,'mid16',tab,False),.48)
    def test_disjoint_groups(self):
        parts=[set(x) for x in b.SEEDS.values()]
        self.assertEqual(sum(map(len,parts)),len(set.union(*parts)))
    @unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'pinned HKB core required')
    def test_frontier_receipt_and_reserve(self):
        h=b.load_actual(os.environ['GOA_HKB_CORE_PATH']);binding=b.bind_hkb_read(h.read)
        w,fg,opt,bw=b.new_fixture(h,260103,2,'cycle_join',25);cap=5000
        s,t,first=b.start(binding,w,fg,cap);remaining=cap-first.total_work
        self.assertTrue(first.ok and first.final_verified)
        goal=max(1,fg.graph.size//8)
        a=_frontier_from_verified_step(s,w,t,first,IntervalUtility(goal),cap,remaining,1000)
        self.assertLessEqual(a.middle_budget,a.free_for_middle)
        if a.action=='middle':self.assertLessEqual(a.middle_budget+a.final_reserve+a.fee,remaining)
        z=_frontier_from_verified_step(s,w,t,first,IntervalUtility(fg.graph.size,0.,.1),cap,remaining,1000)
        self.assertEqual(z.action,'stop') # accepted, no precision utility
        forged=replace(first,final_verified=not first.final_verified)
        z=_frontier_from_verified_step(s,w,t,forged,IntervalUtility(goal),cap,remaining,1000)
        self.assertEqual(z.status,'unbound_receipt')
        z=_frontier_from_verified_step(s,w,object(),first,IntervalUtility(goal),cap,remaining,1000)
        self.assertEqual(z.status,'unbound_receipt')
        z=_frontier_from_verified_step(s,w,t,first,IntervalUtility(goal),cap,remaining+1,1000)
        self.assertEqual(z.status,'unbound_receipt')
        action='middle' if a.action=='middle' else 'direct' if a.action=='direct_final' else 'stop'
        end,work,calls=b.execute_action(s,w,t,first,action,cap,a.fee,a.middle_budget)
        self.assertLessEqual(work,cap)
        self.assertTrue(end.ok and end.final_verified)
        self.assertLessEqual(end.lower,opt);self.assertLessEqual(opt,end.upper)
    @unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'pinned HKB core required')
    def test_actual_novel_graph_and_policy_caps(self):
        h=b.load_actual(os.environ['GOA_HKB_CORE_PATH']);binding=b.bind_hkb_read(h.read)
        ep=[]
        for i,f in enumerate(('triangle_tail','source_split_cycle','duplicate_cycle','mixed_functional')):
            w,fg,opt,bw=b.new_fixture(h,260107,i,f,19)
            ep.append((w,fg,opt,bw,1140,2))
        for m in (*b.STATIC,*b.MODELS):
            rows,_=b.run_policy(binding,tuple(ep),m,{})
            self.assertEqual(len(rows),len(ep))
            for r in rows:
                self.assertEqual(r['unsafe'],0);self.assertLessEqual(r['incremental_work'],1140)
    @unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'pinned HKB core required')
    def test_frontier_negative_budget(self):
        h=b.load_actual(os.environ['GOA_HKB_CORE_PATH']);binding=b.bind_hkb_read(h.read)
        w,fg,opt,bw=b.new_fixture(h,260109,1,'mixed',13)
        s,t,first=b.start(binding,w,fg,500)
        z=_frontier_from_verified_step(s,w,t,first,IntervalUtility(0),500,1,100)
        self.assertEqual(z.status,'advisory_budget');self.assertEqual(z.fee,0)

if __name__=='__main__':unittest.main()
