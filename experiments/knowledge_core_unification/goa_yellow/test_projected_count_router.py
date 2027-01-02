import os,unittest
from dataclasses import replace
from experiments.knowledge_core_unification.goa_yellow.projected_count_router import *
from experiments.knowledge_core_unification.goa_yellow.observed_cutset_pre_deterministic import read_cutset_count
from experiments.knowledge_core_unification.goa_yellow.test_observed_cutset_groups import group_fixture
from experiments.knowledge_core_unification.goa_yellow.test_observed_cutset import TOPO
from experiments.knowledge_core_unification.goa_yellow.benchmark_observed_treewidth import raw_count
from experiments.knowledge_core_unification.goa_yellow.benchmark_extraction import load_core
from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
class ProjectedCountTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=load_core(os.environ['GOA_HKB_CORE_PATH']);cls.b=bind_hkb_read(cls.h.read)
    def test_equal_frozen_methods_and_adaptive_receipts(self):
        for j,k in enumerate(TOPO):
            for l,g in enumerate(('sparse','complete','duplicate_filtered','conflict')):
                w,p,c,o=group_fixture(self.h,889200+j*37+l,4,k,g);i=CutsetIntent(p,c,o)
                truth,slots,*_=raw_count(w,p,CutsetBudget().tree.pattern.max_patterns)
                base={}
                for m in FIXED:
                    z=read_projected_count(self.b,w,i,budget=1000000,method=m)
                    ref=read_cutset_count(self.b,w,i,budget=1000000,method=m)
                    self.assertEqual(z.result,ref);self.assertEqual(z.selection_work,0)
                    self.assertTrue(z.result.count_independently_verified)
                    base[m]=z
                for m in ADAPTIVE:
                    z=read_projected_count(self.b,w,i,budget=1000000,method=m)
                    self.assertTrue(z.result.count_independently_verified,(k,g,m,z.result.reason))
                    self.assertEqual((z.result.pattern_count,z.result.slots),(truth,slots))
                    f=base[z.selected_method]
                    self.assertEqual(z.shared_front_work,f.shared_front_work)
                    if z.selected_method=='direct_stream' and m in ('auto_class','auto_bound') and z.shared_preparation_work:
                        self.assertEqual(z.work_units,f.work_units+z.selection_work+z.shared_preparation_work)
                    elif m=='auto_support' and z.selected_method=='condition_grouped':
                        self.assertEqual(z.work_units,f.work_units+z.selection_work+z.shared_preparation_work)
                    else:self.assertEqual(z.work_units,f.work_units+z.selection_work)
                    if z.decision.class_upper is not None:
                        self.assertLessEqual(base['condition_grouped'].result.residual_computations,z.decision.class_upper)
                    if z.decision.direct_upper is not None:
                        d=base['direct_stream'];self.assertLessEqual(d.work_units-d.shared_front_work-4,z.decision.direct_upper)
                        floor=z.decision.grouped_floor;gr=base['condition_grouped'];self.assertGreaterEqual(gr.work_units-gr.shared_front_work-4,floor)
    def test_exact_caps_and_stale_refusal(self):
        w,p,c,o=group_fixture(self.h,889801,4,'k4','duplicate_classes');i=CutsetIntent(p,c,o)
        for m in ADAPTIVE:
            z=read_projected_count(self.b,w,i,budget=100000,method=m)
            for cap in (0,1,7,32,z.shared_front_work,z.work_units-1,z.work_units):
                r=read_projected_count(self.b,w,i,budget=cap,method=m)
                self.assertLessEqual(r.work_units,cap)
                if r.result.count_independently_verified:self.assertEqual(r.result.pattern_count,z.result.pattern_count)
                else:self.assertIsNone(r.result.pattern_count);self.assertFalse(r.result.current_edges)
            stale=read_projected_count(self.b,w,replace(i,pattern=replace(p,generation='stale')),budget=100000,method=m)
            self.assertFalse(stale.result.count_independently_verified);self.assertIsNone(stale.decision)
            for x in (replace(i,include_conditions=True),replace(i,expand_all=True),replace(i,selected_assignments=(tuple(v.subjects[0] for v in p.variables),))):
                with self.assertRaises(ValueError):read_projected_count(self.b,w,x,budget=100000,method=m)
if __name__=='__main__':unittest.main()
