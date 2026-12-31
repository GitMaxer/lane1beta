import unittest,torch
from ziwago.core.dendrite import DendriticTree
from ziwago.cortex.source_qualified_afferent import FrozenSourceAfferent
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
class SnapshotReceiverTests(unittest.TestCase):
    def test_native_snapshot_without_allowlist_changes(self):
        stock=DendriticTree(128,64,7,seed=12);rich=torch.arange(256,dtype=torch.float32)+1
        d=FrozenSourceAfferent(stock,rich,seed=2,gain=2.)
        state=export_runtime_tree(d);e=load_runtime_tree(None,state)
        self.assertIs(type(e),FrozenSourceAfferent)
        self.assertTrue(torch.equal(e.w_syn,d.w_syn));self.assertTrue(torch.equal(e.rich,d.rich));self.assertTrue(torch.equal(e.mask,d.mask))
        e.set_rich(torch.zeros(256),absent=True);self.assertEqual(float(torch.norm(e.rich)),0.)
        self.assertEqual(e.learn(),0.);self.assertEqual(e.learn_apical_gate(),0.)
        self.assertTrue(torch.equal(e.w_syn[:,:64],stock.w_syn))
    def test_native_step_matches_extended_tree_and_readonly_plan(self):
        from ziwago.organism.flat import _evaluation_patch_plan
        d=FrozenSourceAfferent(DendriticTree(128,64,7,seed=12),torch.arange(256,dtype=torch.float32)+1,seed=2,gain=2.)
        e=load_runtime_tree(None,export_runtime_tree(d))
        self.assertNotIn('step',{n for n,action,_ in _evaluation_patch_plan(d) if action=='learn_false'})
        cue=torch.arange(64,dtype=torch.float32).reshape(1,-1)/64
        sp=torch.zeros(1,128);a=torch.zeros_like(sp);r1=[];r2=[]
        rich=e.rich*torch.linalg.vector_norm(cue,dim=-1,keepdim=True)*e.gain
        z1=d.step(cue,sp,apical_potential=a,dt=1.,plateau_receipt=r1)
        z2=DendriticTree.step(e,torch.cat((cue,rich),dim=-1),sp,apical_potential=a,dt=1.,plateau_receipt=r2)
        self.assertTrue(torch.equal(z1,z2));self.assertEqual(len(r1),len(r2))
        for x,y in zip(r1,r2):self.assertTrue(torch.equal(x,y))
