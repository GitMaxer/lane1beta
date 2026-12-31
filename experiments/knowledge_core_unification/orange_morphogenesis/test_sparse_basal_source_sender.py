import unittest
import numpy as np
import torch
from .sparse_basal_source_sender import SparseBasalSourceSender,sparse_basal_context
class TestSparseBasal(unittest.TestCase):
    def test_native_port_only(self):
        class Col:
            def step(self,x_ff,**kw):return kw.get('role_vsa_basal_drive')
        c=Col();s=SparseBasalSourceSender(128,256,7);self.assertEqual(len(torch.unique(s.idx)),256);self.assertEqual(s.weight.numel(),256)
        x=torch.ones((1,64));f=np.ones(256);s.set(f,1.)
        with sparse_basal_context(Col,{id(c):s}):
            d=c.step(x);self.assertEqual(d.shape,(1,128));self.assertTrue(torch.all((d>=0)&(d<=.5)));self.assertTrue(torch.equal(d,s.last))
            s.set(np.zeros(256),1.);self.assertIsNone(c.step(x));self.assertEqual(float(s.last.sum()),0.)
            with self.assertRaises(ValueError):c.step(x,role_vsa_basal_drive=torch.zeros(1,128))
        self.assertIsNone(c.step(x))
