import unittest
import torch
from margin_guard import project
class ProjectionTests(unittest.TestCase):
    def test_exact_single_halfspace(self):
        x=torch.tensor([2.,-3.,4.]);A=torch.tensor([[-1.,0.,0.]],dtype=torch.float64);b=torch.tensor([-.2],dtype=torch.float64)
        z,m=project(x,A,b)
        torch.testing.assert_close(z,torch.tensor([.2,-3.,4.]))
        self.assertEqual(m['active'],1);self.assertLess(float(z.norm()),float(x.norm()))
        torch.testing.assert_close(x,torch.tensor([2.,-3.,4.]))
    def test_no_intervention_identity(self):
        x=torch.tensor([2.,1.]);A=torch.tensor([[1.,0.],[-1.,0.]])
        z,m=project(x,A,torch.tensor([0.,-3.]))
        self.assertIs(z,x);self.assertEqual(m['ratio'],1.)
        self.assertIs(project(x,A[:0],torch.empty(0))[0],x)
    def test_zero_floor_conflicting_positive_constraints(self):
        x=torch.tensor([2.,1.,-5.]);A=torch.tensor([[-1.,0.,0.],[1.,0.,0.],[0.,-1.,0.]],dtype=torch.float64)
        z,m=project(x,A,torch.zeros(3,dtype=torch.float64))
        torch.testing.assert_close(z,torch.tensor([0.,0.,-5.]))
    def test_nonorthogonal_geometry(self):
        x=torch.tensor([1.,2.,3.]);A=torch.tensor([[-1.,0.,0.],[-1.,-1.,0.]],dtype=torch.float64)
        z,m=project(x,A,torch.tensor([-.1,-.3],dtype=torch.float64))
        self.assertTrue(bool((A@z.double()>=torch.tensor([-.1,-.3],dtype=torch.float64)-2e-6).all()))
        self.assertLessEqual(float(z.norm()),float(x.norm()))
        # Nonbinding first constraint at optimal [-.35,.65,3].
        torch.testing.assert_close(z,torch.tensor([-.35,.65,3.]),atol=2e-6,rtol=0.)
    def test_random_constraint_safety(self):
        gen=torch.Generator().manual_seed(151)
        for _ in range(50):
            x=torch.randn(32,generator=gen);A=torch.randn(24,32,generator=gen,dtype=torch.double)
            b=-torch.rand(24,generator=gen,dtype=torch.double)
            z,m=project(x,A,b)
            self.assertTrue(bool((A@z.double()>=b-2e-5).all()))
            self.assertLessEqual(float(z.double().norm()),float(x.double().norm())+1e-6)
    def test_nonfinite_and_nonfeasible(self):
        x=torch.tensor([1.,2.])
        for a,b in [(torch.tensor([[float('nan'),0.]]),torch.zeros(1)),(torch.ones(1,2),torch.ones(1))]:
            with self.assertRaises(RuntimeError):project(x,a,b)
if __name__=='__main__':unittest.main()
