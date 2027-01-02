import os,unittest
from dataclasses import replace
try:
    from .incremental_interval import IncrementalIntervalSearch,audit_interval_state
    from .benchmark_incremental_interval import fixture,load_actual,run_incremental
    from .hkb_direct import bind_hkb_read
except ImportError:
    from incremental_interval import IncrementalIntervalSearch,audit_interval_state
    from benchmark_incremental_interval import fixture,load_actual,run_incremental
    from anytime_snapshot.hkb_direct import bind_hkb_read

@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'pinned HKB core required')
class IncrementalIntervalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=load_actual(os.environ['GOA_HKB_CORE_PATH']);cls.binding=bind_hkb_read(cls.h.read)
    def create(self,f='cycle_join',n=13,cap=30000):
        w,fg,opt,bw=fixture(self.h,225101,1,f,n);t=object()
        return w,fg,opt,t,IncrementalIntervalSearch(self.binding,w,fg,token=t,total_budget=cap)
    def advance(self,w,fg,t,s,budget):
        return s.advance(w,fg,token=t,budget=budget)
    def test_exact_odd_cycle_branch_partition(self):
        w,fg,opt,t,s=self.create();z=self.advance(w,fg,t,s,30000)
        self.assertTrue(z.ok);self.assertEqual((z.lower,z.upper,opt),(2,2,2));self.assertGreater(len(z.state.splits),0)
        a=audit_interval_state(fg.graph,z.state,z.audit.work)
        self.assertTrue(a.ok);self.assertEqual(a.work,z.audit.work)
        self.assertFalse(audit_interval_state(fg.graph,z.state,a.work-1).ok)
    def test_forged_tree_leaf_cover_and_queue_refuse(self):
        w,fg,opt,t,s=self.create();z=self.advance(w,fg,t,s,30000);st=z.state;g=fg.graph
        for bad in (replace(st,leaves=st.leaves[:-1]),replace(st,splits=st.splits[:-1]),
                    replace(st,upper=1),replace(st,best=g.all_vertices,lower=g.size),
                    replace(st,classes=(g.all_vertices,))):
            self.assertFalse(audit_interval_state(g,bad,30000).ok)
        # Find genuinely open branch state and remove active leaf from queue.
        open_state=None
        for budget in (800,1000,1200,1600,2000):
            w,fg,opt,t,s=self.create(cap=budget);z=self.advance(w,fg,t,s,budget)
            if z.ok and z.state.phase=='branch' and z.lower<z.upper and z.state.queue:
                open_state=z.state;break
        self.assertIsNotNone(open_state)
        bad=replace(open_state,queue=())
        self.assertFalse(audit_interval_state(fg.graph,bad,30000).ok)
        leaf=open_state.leaves[0]
        bad=replace(open_state,leaves=(replace(leaf,upper=leaf.upper+1),*open_state.leaves[1:]))
        self.assertFalse(audit_interval_state(fg.graph,bad,30000).ok)
    def test_incremental_monotone_and_prefix_retention(self):
        w,fg,opt,t,s=self.create(cap=20000);last=None;total=0
        for cap in (1,32,128,256,512,1024,2048,4096,10000,20000):
            z=self.advance(w,fg,t,s,cap);total+=z.work
            self.assertEqual(z.total_work,total);self.assertLessEqual(total,20000)
            if z.ok:
                self.assertLessEqual(z.lower,opt);self.assertLessEqual(opt,z.upper)
                if last:
                    self.assertGreaterEqual(z.lower,last.lower);self.assertLessEqual(z.upper,last.upper)
                    self.assertEqual(z.state.splits[:len(last.state.splits)],last.state.splits)
                    self.assertEqual(z.state.classes[:len(last.state.classes)],last.state.classes)
                last=z
        self.assertIsNotNone(last);self.assertEqual(last.lower,last.upper)
    def test_foreign_token_and_new_snapshot_refuse(self):
        w,fg,opt,t,s=self.create();a=self.advance(w,fg,t,s,1000)
        z=s.advance(w,fg,token=object(),budget=32);self.assertFalse(z.ok)
        foreign=replace(fg)
        z=s.advance(w,foreign,token=t,budget=32);self.assertFalse(z.ok)
        revised=w.revise(retract=(w.facts[0].key,))
        z=s.advance(revised,fg,token=t,budget=32);self.assertFalse(z.ok)
        self.assertFalse(self.advance(w,fg,t,s,32).ok)
    def test_wide_word_scaling_and_all_caps(self):
        for f,n in (('dense',13),('mixed',25),('cycle_join',65),('paired_cycles',65)):
            w,fg,opt,t,s=self.create(f,n,cap=n*600)
            prev=None
            for cap in (n*20,n*60,n*200,n*600):
                z=self.advance(w,fg,t,s,cap)
                self.assertLessEqual(z.total_work,n*600)
                if z.ok:
                    self.assertLessEqual(z.lower,opt);self.assertLessEqual(opt,z.upper)
                    if prev:self.assertGreaterEqual(z.lower,prev.lower);self.assertLessEqual(z.upper,prev.upper)
                    prev=z
            self.assertTrue(prev.ok);self.assertEqual(prev.lower,prev.upper)
    def test_malformed_current_color_cursor_refuse(self):
        w,fg,opt,t,s=self.create(cap=400)
        z=self.advance(w,fg,t,s,400);self.assertTrue(z.ok)
        self.assertFalse(audit_interval_state(fg.graph,replace(z.state,available=fg.graph.all_vertices),10000).ok)

if __name__=='__main__':unittest.main()
