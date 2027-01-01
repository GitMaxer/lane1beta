"""Pure transport contracts; actual physical campaign is native_audit --native."""
import unittest
import importlib.util
import numpy as np

from .native import BranchPacket, PacketSet, digest, transport, select_hypothesis, _bounded_delta


class TransportContracts(unittest.TestCase):
    def panel(self):
        x=np.arange(256,dtype=np.float32)
        y=np.roll(x,17)
        return PacketSet('h', (BranchPacket('a',0,.8,x),BranchPacket('b',1,.6,y)),(0,1),(.4,.6),3)

    def test_no_overwrite_and_full_width(self):
        q=self.panel()
        pins=[digest(p.payload) for p in q.packets]
        entries=transport(q)
        for p,tiles in entries:
            self.assertEqual(tiles.shape,(4,64))
            np.testing.assert_array_equal(tiles.flatten(),p.payload)
            with self.assertRaises(ValueError):
                p.payload.setflags(write=True)
        sham=transport(q,early_mix=True)
        self.assertEqual([x.shape for _,x in entries],[x.shape for _,x in sham])
        self.assertNotEqual(digest(entries[0][1]),digest(sham[0][1]))
        np.testing.assert_array_equal(sham[0][1],sham[1][1])
        self.assertEqual(pins,[digest(p.payload) for p in q.packets])

    def test_distinct_hypotheses_refuse_ties(self):
        q=self.panel()
        self.assertEqual(select_hypothesis(q),('a','selected'))
        a,b=q.packets
        ambiguous=PacketSet('h',(a,BranchPacket(b.record_id,b.zone,.79,b.payload)))
        self.assertEqual(select_hypothesis(ambiguous),(None,'ambiguous_hypotheses'))
        self.assertEqual(select_hypothesis(PacketSet('empty',())),(None,'no_positive_hypothesis'))
        with self.assertRaises(ValueError):
            PacketSet('h',(a,a))

    def test_payload_validation(self):
        for a in (np.zeros(13),np.zeros((4,64)),np.repeat(np.nan,64),np.zeros(1024)):
            with self.assertRaises(ValueError):
                BranchPacket('x',0,.5,a)
        with self.assertRaises(ValueError):
            BranchPacket('x',0,np.inf,np.zeros(64))
        x=np.arange(64,dtype=np.float32)
        p=BranchPacket('p',0,.3,x)
        x[:]=0
        self.assertGreater(float(p.payload.sum()),0.)

    @unittest.skipUnless(importlib.util.find_spec('torch') is not None, 'physical Torch dependency absent')
    def test_real_torch_readout_bound(self):
        import torch
        base=torch.tensor([1.,2.,3.]); branch=torch.tensor([-8.,15.,-3.])
        delta=_bounded_delta(base,branch,.2)
        self.assertLessEqual(float(delta.norm()),.2*float((base-base.mean()).norm())+1e-6)
        self.assertTrue(torch.equal(_bounded_delta(torch.ones(3),branch,.2),torch.zeros(3)))
        self.assertAlmostEqual(float(delta.mean()),0.,places=6)


if __name__ == '__main__':
    unittest.main()
