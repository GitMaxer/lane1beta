import unittest,torch
from .physiological_facilitation import BranchTrace
class Stub:
    def __init__(self):self.k=4;self.native_d=4;self.w_syn=torch.arange(32,dtype=torch.float64).reshape(4,8)/32
class TestBranchTrace(unittest.TestCase):
    def test_trace_order_immutability_and_guards(self):
        tree=Stub();other=Stub();a=BranchTrace(tree);b=BranchTrace(tree);p=torch.zeros(1,2,4,dtype=torch.float64);q=p+torch.tensor([5.,-3.,6.,0.]);r=p+torch.tensor([1.,8.,-2.,1.]);a.observe(tree,p,q);a.observe(tree,q,r);b.observe(tree,p,r);b.observe(tree,r,q);a.observe(tree,r,p);b.observe(tree,q,p);self.assertFalse(torch.equal(a.state,b.state));base=tree.w_syn.clone();u=a.conductance(tree);v=a.conductance(tree,permutation=torch.tensor([1,0,3,2]));self.assertFalse(torch.equal(u,v));torch.testing.assert_close(u[:,:4].norm(),base[:,:4].norm());torch.testing.assert_close(v[:,:4].norm(),base[:,:4].norm());self.assertTrue(torch.equal(u[:,4:],base[:,4:]));self.assertTrue(torch.equal(tree.w_syn,base));before=a.state.clone();a.observe(tree,p,p,dt=64.);torch.testing.assert_close(a.state,before/torch.exp(torch.tensor(1.,dtype=before.dtype)));a.reset();torch.testing.assert_close(a.conductance(tree),base)
        with self.assertRaises(ValueError):a.conductance(other)
        with self.assertRaises(ValueError):a.conductance(tree,permutation=torch.tensor([0,0,1,2]))
