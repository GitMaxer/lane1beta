import unittest
import torch
from ring_history import RingHistory
from sparse_mesh import SparseMesh

class Tests(unittest.TestCase):
    def test_initial(self):
        r=RingHistory(3,torch.ones(2,4))
        for d in range(1,4): self.assertEqual(r.lag(d).count_nonzero().item(),0)
    def test_wrap(self):
        r=RingHistory(3,torch.zeros(1,2))
        for i in range(1,12):
            r.push(torch.full((1,2),float(i)))
            for d in range(1,4):
                torch.testing.assert_close(r.lag(d),torch.full((1,2),float(max(0,i-d+1))))
    def test_copy(self):
        x=torch.ones(1,2); r=RingHistory(2,x); r.push(x); x.zero_()
        torch.testing.assert_close(r.lag(1),torch.ones_like(x))
    def test_delivery(self):
        m=SparseMesh(2,torch.tensor([0,1]),torch.tensor([1,0]),torch.tensor([1,3]),torch.tensor([2.,-1.]))
        r=RingHistory(3,torch.zeros(2,2))
        for i in range(12):
            r.push(torch.full((2,2),float(i)))
            h=torch.stack([r.lag(d) for d in range(1,4)])
            torch.testing.assert_close(r.deliver(m),m.deliver(h))
    def test_invalid(self):
        r=RingHistory(2,torch.zeros(1,2))
        with self.assertRaises(ValueError): r.lag(0)
        with self.assertRaises(ValueError): r.push(torch.zeros(2,2))
