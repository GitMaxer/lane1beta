import unittest,torch
from ziwago.core.dendrite import DendriticTree
from .grouped_dendritic_field import GroupedDendrites
class TestEnergyMatch(unittest.TestCase):
    def test_overlap_energy_and_prefix(self):
        g=GroupedDendrites(DendriticTree(32,320,7,seed=95),4);g.shards=[torch.arange(64,128)]*4;g.match_energy=True
        x=torch.randn(1,320);r=g.split(x)
        torch.testing.assert_close(sum((q[:,64:]**2).sum() for q in r),(x[:,64:]**2).sum(),rtol=1e-6,atol=1e-6)
        self.assertTrue(all(torch.equal(q[:,:64],x[:,:64]) for q in r))
