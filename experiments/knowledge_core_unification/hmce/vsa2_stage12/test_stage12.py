import unittest
import numpy as np,torch
from .temporal import ArrivalLedger,Identity
from .geometry import TypedCharts,choose_angle
from .semantic import order
from .efficacy import value,permitted,rotate_slots,Receipt
from .native import select_transfer,attenuate
from ..vsa2_stage11.composition import field
from ...global_merge.native_memory_response import code

class Stage12(unittest.TestCase):
    def test_arrival(self):
        a=ArrivalLedger();a.advance([0]);a.advance([1])
        self.assertEqual(a.relation(0,1),('arrival_order',0));self.assertEqual(a.relation(1,0),('arrival_order',2))
        a.advance([0]);self.assertEqual(a.relation(0,1),('ambiguous',None))
        self.assertEqual(a.relation(0,2)[1],None)
    def test_coarrival(self):
        a=ArrivalLedger();a.advance([0,1,None]);self.assertEqual(a.relation(0,1)[1],1)
        with self.assertRaises(ValueError):a.relation(0,0)
    def test_identity_unknown(self):
        x=np.eye(2);m=Identity([(0,x[0]),(1,x[1])],[(0,x[0]),(1,x[1]),(None,-x[0])])
        self.assertEqual(m.read(x[0]),0);self.assertIsNone(m.read(-x[0]))
    def test_order(self):
        a=np.arange(4*64).reshape(4,64);x=order(a);y=order(a[::-1])
        np.testing.assert_allclose(x[:64],y[:64]);np.testing.assert_allclose(x[64:128],-y[64:128],atol=1e-14)
    def test_typed_chart(self):
        f=field(0,0);v={'head':(np.arange(64),None)}
        chart=TypedCharts([((f,None,None,None),v)]*2);x=chart.transport(f,.25)
        np.testing.assert_array_equal(chart.transport(f,0),code(f));self.assertAlmostEqual(np.linalg.norm(x),1.)
        self.assertAlmostEqual(float(x@code(f)),np.cos(.25))
        with self.assertRaises(ValueError):chart.transport(f,.5)
    def test_angle_qualification(self):
        d=lambda c,w,l:dict(correct=c,wrong=w,physical_delta=l)
        self.assertEqual(choose_angle({0.:d(1,0,0),.25:d(2,1,1),-.25:d(2,0,1)}),-.25)
        self.assertEqual(choose_angle({0.:d(1,0,0),.25:d(2,0,0)}),0.)
    def test_efficacy(self):
        a=torch.tensor([.8,.4]);b=torch.tensor([.7,.45]);z=torch.tensor([.6,.4]);mask=torch.tensor([True,False])
        gain,cost=value(a,b,z,mask);self.assertTrue(permitted(gain,cost));self.assertFalse(permitted(0.,0.));self.assertFalse(permitted(.1,.3))
    def test_slot_sham(self):
        w=torch.tensor([[.4,.4,0.,.2]]);d=torch.tensor([[-.05,.03,0.,.02]]);q=rotate_slots(d,w)
        self.assertAlmostEqual(float(q.norm()),float(d.norm()));self.assertAlmostEqual(float(q.sum()),0.,places=7);self.assertEqual(float(q[0,2]),0.)
    def test_unissued_receipt(self):
        a=Receipt()
        with self.assertRaises(ValueError):a.commit(object())
    def test_selected_branch_rows(self):
        a=torch.ones(3,7);w=torch.ones(7,3,4);b=2*a;v=2*w
        p,c=select_transfer(((a,w),),((b,v),),(2,5));self.assertEqual(c,{'2':1,'5':1})
        self.assertTrue(torch.equal(p[0][0][:,1],a[:,1]));self.assertTrue(torch.equal(p[0][1][5],v[5]))
        self.assertTrue(torch.allclose(attenuate(((a,w),),2)[0][0][:,2],a[:,2]*.8))
if __name__=='__main__':unittest.main()
