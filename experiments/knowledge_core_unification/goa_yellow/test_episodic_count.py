import os,unittest
from dataclasses import replace
from unittest.mock import patch
from experiments.knowledge_core_unification.goa_yellow import episodic_count as mod
from experiments.knowledge_core_unification.goa_yellow.episodic_count import *
from experiments.knowledge_core_unification.goa_yellow.observed_cutset import read_cutset_count
from experiments.knowledge_core_unification.goa_yellow.test_observed_cutset_groups import group_fixture
from experiments.knowledge_core_unification.goa_yellow.test_observed_cutset import TOPO
from experiments.knowledge_core_unification.goa_yellow.benchmark_observed_treewidth import raw_count
from experiments.knowledge_core_unification.goa_yellow.benchmark_extraction import load_core
from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
class EpisodicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=load_core(os.environ['GOA_HKB_CORE_PATH']);cls.b=bind_hkb_read(cls.h.read)
    def test_exact_per_partition_independent_count(self):
        for j,k in enumerate(TOPO):
            for l,g in enumerate(('sparse','complete','duplicate_filtered','conflict')):
                w,p,c,o=group_fixture(self.h,899200+j*37+l,4,k,g);i=CutsetIntent(p,c,o);root=c[0]
                truth,slots,*_=raw_count(w,p,CutsetBudget().tree.pattern.max_patterns)
                by={}
                for v in next(v.subjects for v in p.variables if v.name==root):
                    ps=replace(p,variables=tuple(replace(x,subjects=(v,)) if x.name==root else x for x in p.variables))
                    by[v]=raw_count(w,ps,CutsetBudget().tree.pattern.max_patterns)[0]
                self.assertEqual(sum(by.values()),truth)
                for mode in POLICIES:
                    seen={};fn=mod._reference_partition
                    def observe(root,value,*args):
                        self.assertNotIn(value,seen);z=fn(root,value,*args);seen[value]=z;return z
                    with patch.object(mod,'_reference_partition',observe):
                        z=read_episodic_count(self.b,w,i,budget=1000000,policy=mode,partition_variable=root)
                    self.assertTrue(z.count_independently_verified,(k,g,mode,z.reason))
                    self.assertEqual(seen,by);self.assertEqual((z.count,z.slots),(truth,slots))
                    self.assertEqual(z.verified_partitions,z.partition_universe)
                    self.assertEqual(z.work_units,z.shared_setup_work+z.final_work+sum(x.producer_work+x.verifier_work+x.policy_work for x in z.episodes))
    def test_no_partial_count_and_replay_tamper(self):
        w,p,c,o=group_fixture(self.h,899801,8,'k4','duplicate_classes');i=CutsetIntent(p,c,o)
        z=read_episodic_count(self.b,w,i,budget=1000000,policy='online',partition_variable=c[0]);self.assertTrue(z.count_independently_verified)
        for cap in (0,1,7,32,z.shared_setup_work,z.work_units-1,z.work_units):
            r=read_episodic_count(self.b,w,i,budget=cap,policy='online',partition_variable=c[0]);self.assertLessEqual(r.work_units,cap)
            if r.count_independently_verified:self.assertEqual(r.count,z.count)
            else:self.assertIsNone(r.count);self.assertFalse(r.current_edges or r.slots)
        fn=mod._reference_partition
        with patch.object(mod,'_reference_partition',lambda *a,**k:fn(*a,**k)+1):
            r=read_episodic_count(self.b,w,i,budget=1000000,policy='online',partition_variable=c[0]);self.assertFalse(r.count_independently_verified);self.assertIsNone(r.count)
        cur=mod._current;calls=0
        def stale(*a):
            nonlocal calls
            calls+=1;return cur(*a) if calls==1 else False
        with patch.object(mod,'_current',stale):
            r=read_episodic_count(self.b,w,i,budget=1000000,policy='online',partition_variable=c[0]);self.assertFalse(r.count_independently_verified);self.assertIsNone(r.count);self.assertFalse(r.episodes)
        with self.assertRaises(ValueError):read_episodic_count(self.b,w,replace(i,include_conditions=True),budget=1000000,policy='online',partition_variable=c[0])
if __name__=='__main__':unittest.main()
