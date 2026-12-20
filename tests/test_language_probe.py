import unittest
import numpy as np
import torch
from ziwago.scco.language_probe import TemporalProbe,fit_linear,metrics

class LanguageProbeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.p=TemporalProbe(8,(10,11))
        self.x=np.zeros((4,8));self.x[0,0]=1;self.x[1,2]=1
        self.t=np.arange(4,dtype=np.int64)
    def test_binary_width_and_time_contract(self):
        self.assertEqual(self.p.features(self.x,self.t,binary=True).shape,(516,))
        for x,t in ((self.x[:,:7],self.t),(self.x,np.array([1,2,4,5])),(self.x+.1,self.t),(self.x,np.arange(4,dtype=float)),(self.x*np.nan,self.t)):
            with self.assertRaises(ValueError):self.p.features(x,t,binary=True)
    def test_features_do_not_modify_inputs(self):
        old=self.x.copy();self.p.features(self.x,self.t,binary=True,mode='reverse');np.testing.assert_array_equal(self.x,old)
    def test_aggregation_ablation(self):
        o=self.p.features(self.x,self.t);r=self.p.features(self.x,self.t,mode='reverse')
        self.assertFalse(torch.equal(o,r))
        a=self.p.features(self.x,self.t,mode='mean');b=self.p.features(self.x[::-1],self.t,mode='mean');torch.testing.assert_close(a,b,rtol=0,atol=0)
    def test_fit_head_no_encoder_changes(self):
        x=torch.stack([self.p.features(self.x,self.t),self.p.features(self.x[::-1],self.t)])
        a=self.p.loop.mesh_vector_encoder.clone();b=self.p.loop.temporal_encoder.clone()
        self.p.fit(x,[10,11],steps=100)
        self.assertTrue(torch.equal(a,self.p.loop.mesh_vector_encoder));self.assertTrue(torch.equal(b,self.p.loop.temporal_encoder));self.assertEqual(metrics(self.p.logits(x),[0,1])['accuracy'],1.)
    def test_fit_refuses_missing_class(self):
        x=self.p.features(self.x,self.t).unsqueeze(0)
        with self.assertRaises(ValueError):self.p.fit(x,[10])
    def test_all_zero_silence_no_hidden_bias(self):
        x=torch.stack([self.p.features(self.x,self.t),self.p.features(self.x[::-1],self.t)])
        self.p.fit(x,[10,11],steps=10);self.assertEqual(self.p.logits(self.p.features(np.zeros_like(self.x),self.t)).tolist(),[0.,0.])
    def test_unfitted_probe_rejected(self):
        with self.assertRaises(RuntimeError):self.p.logits(torch.zeros(516))
    def test_train_test_split_balanced(self):
        from run_integration_04 import split,OBJECTS,SUBJECTS
        d=split(211);a=d['train'];b=d['test'];self.assertEqual(len(a),32);self.assertEqual(len(b),32);self.assertTrue(set(a).isdisjoint(b));self.assertEqual(set(d['calibration']),set(a))
        for rows in (a,b):
            for sub in SUBJECTS:self.assertEqual(sum(r[0]==sub for r in rows),4)
            for obj in OBJECTS:self.assertEqual([sum(r[1]==obj and r[2]==i for r in rows) for i in (0,1)],[2,2])
