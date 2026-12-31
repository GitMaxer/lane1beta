import unittest
import numpy as np
import torch
from ziwago.core.dendrite import DendriticTree
from .branch_local_credit import physical_input,measured_voltage,train_branch,recode_tree

class BranchCreditTest(unittest.TestCase):
    def test_prefix_and_equivariant_sham(self):
        torch.set_num_threads(1);rng=np.random.default_rng(42);c=rng.normal(size=64);z=rng.normal(size=256);p=rng.permutation(256);s=rng.choice((-1.,1.),256)
        tree=DendriticTree(32,320,seed=33101);t=DendriticTree(32,320,seed=33109);x=physical_input(c,z);y=physical_input(c,z[p]*s);recoded=recode_tree(tree,p,s)
        a=measured_voltage(tree,x);b=measured_voltage(recoded,y);torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-5)
        target=measured_voltage(t,x);prefix=tree.w_syn[:,:64].clone();alpha=tree.alpha.clone();train_branch(tree,x,target);train_branch(recoded,y,target)
        self.assertTrue(torch.equal(prefix,tree.w_syn[:,:64]));self.assertTrue(torch.equal(alpha,tree.alpha));torch.testing.assert_close(recode_tree(tree,p,s).w_syn,recoded.w_syn,rtol=1e-5,atol=1e-6)
        with self.assertRaises(ValueError):train_branch(tree,x,target+float('nan'))
