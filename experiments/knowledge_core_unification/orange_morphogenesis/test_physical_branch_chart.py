import unittest,numpy as np,torch
from copy import deepcopy
from .physical_branch_chart import PhysicalBranchChart
from ziwago.core.dendrite import DendriticTree
from ziwago.cortex.source_qualified_afferent import FrozenSourceAfferent
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
class ChartTests(unittest.TestCase):
    def test_isometry_and_actual_masked_receiver_projection(self):
        chart=PhysicalBranchChart(12);a=np.arange(14,dtype=float)-6.5;z=chart.encode(a)
        np.testing.assert_allclose(np.linalg.norm(z),np.linalg.norm(a),atol=1e-12)
        layouts=[]
        for i in range(2):
            stock=DendriticTree(128,64,7,seed=5+i)
            tree=FrozenSourceAfferent(stock,torch.ones(256),seed=22+i,gain=2.)
            chart.configure(tree,i,norm=1.25)
            mask=(torch.arange(7)[:,None]==tree.mask[None,:]).float()
            raw=torch.as_tensor(z,dtype=torch.float32)@(tree.w_syn[:,64:]*mask[:,64:]).T
            np.testing.assert_allclose(raw.numpy(),1.25*a[i*7:i*7+7],atol=1e-6)
            self.assertTrue(torch.equal(tree.w_syn[:,:64],stock.w_syn))
            self.assertTrue(torch.equal(tree.mask[:64],stock.mask))
            np.testing.assert_allclose(torch.linalg.vector_norm(tree.w_syn[:,64:],dim=1).numpy(),1.25,atol=1e-7)
            e=load_runtime_tree(None,export_runtime_tree(tree));self.assertTrue(torch.equal(tree.w_syn,e.w_syn));self.assertTrue(torch.equal(tree.mask,e.mask))
            layouts.append(tree.w_syn[:,64:].clone())
        self.assertEqual(int(torch.count_nonzero(torch.cat(layouts))),256)
    def test_invalid_is_rejected(self):
        chart=PhysicalBranchChart(0)
        with self.assertRaises(ValueError):chart.encode(np.zeros(13))
        with self.assertRaises(ValueError):chart.encode(np.full(14,np.nan))
