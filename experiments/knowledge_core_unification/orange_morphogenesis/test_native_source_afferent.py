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
