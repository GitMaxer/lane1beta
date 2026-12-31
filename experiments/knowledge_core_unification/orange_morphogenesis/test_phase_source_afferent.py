import unittest,torch
from ziwago.core.dendrite import DendriticTree
from ziwago.cortex.phase_source_afferent import PhaseSourceAfferent
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
class PhaseSourceTests(unittest.TestCase):
    def test_equal_cycle_input_energy_and_snapshot(self):
        rich=torch.arange(256,dtype=torch.float32)-127.;d=PhaseSourceAfferent(DendriticTree(128,64,7,seed=12),rich,seed=23,gain=.75);x=torch.ones(1,64)/8;sp=torch.zeros(1,128);a=[]
        for i in range(4):
            self.assertEqual(d.phase_cursor,i)
            v=d.phase_input(x);a.append(v)
            e=load_runtime_tree(None,export_runtime_tree(d));direct=DendriticTree.step(e,torch.cat((x,v),1),sp);out=d.step(x,sp)
            self.assertTrue(torch.equal(out,direct))
            self.assertLessEqual(float(v.norm()),1.5+1e-6)
        self.assertEqual(d.phase_cursor,0)
        self.assertAlmostEqual(float(sum(v.square().sum() for v in a)),4*.75**2,places=5)
        for i in range(4):
            for j in range(i):self.assertEqual(float((a[i]*a[j]).abs().sum()),0.)
        d.step(x,sp);d.set_rich(-rich);self.assertEqual(d.phase_cursor,1)
        e=load_runtime_tree(None,export_runtime_tree(d));self.assertEqual(e.phase_cursor,1);self.assertTrue(torch.equal(d.step(x,sp),e.step(x,sp)))
    def test_invalid_step_does_not_consume_phase(self):
        d=PhaseSourceAfferent(DendriticTree(128,64,7,seed=12),torch.ones(256),seed=23)
        with self.assertRaises(ValueError):d.step(torch.ones(1,63),torch.zeros(1,128))
        self.assertEqual(d.phase_cursor,0)
    def test_bad_partition_refused_without_clock_update(self):
        d=PhaseSourceAfferent(DendriticTree(128,64,7,seed=12),torch.ones(256),seed=23)
        d.phase_groups.zero_()
        with self.assertRaises(ValueError):d.step(torch.ones(1,64),torch.zeros(1,128))
        self.assertEqual(d.phase_cursor,0)
