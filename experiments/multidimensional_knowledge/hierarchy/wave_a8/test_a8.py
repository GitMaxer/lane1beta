import unittest
import numpy as np
from experiment_a8 import *

class A8Test(unittest.TestCase):
    def test_scarce_count_budget(self):
        counts=np.ones(S.labels)*20;counts[:100]=4;counts[7]=0
        ids=select_scarce(counts,2450000);self.assertEqual(len(ids),99);self.assertNotIn(7,ids)
        self.assertTrue(np.all(counts[ids]<=8))
    def test_overlay_confidence_refusal(self):
        ids=np.array([0],dtype=np.int32);seen=np.ones(S.leaves,dtype=bool);seen[127]=False
        y=np.zeros((20,S.labels),dtype=bool);y[:6,0]=True;y[12:,127]=True
        p=np.zeros_like(y);scores=np.zeros((20,1));scores[:6,0]=8;scores[6:,0]=1
        cut,r=calibrate_overlay(p,scores,y,ids,seen)
        self.assertTrue(r["enabled"]);self.assertEqual(r["selected"]["correct"],6)
        self.assertEqual(r["selected"]["false"],0);self.assertLessEqual(r["selected"]["unknown_extra_per_facet"],.05)
        # Fully confounded strong evidence, no qualifying confidence.
        scores[:]=8;y[:6,0]=False;y[0,0]=True
        cut,r=calibrate_overlay(p,scores,y,ids,seen);self.assertFalse(r["enabled"]);self.assertTrue(np.isinf(cut))
    def test_compressed_dense_and_exact_common(self):
        w=np.random.default_rng(1).normal(size=(S.p+1,S.labels))*.1
        d=DenseHead(w.astype(np.float32));q=quantized_int16(w)
        x=np.random.default_rng(2).random((4,S.p))
        self.assertLess(float(np.max(np.abs(d.predict(x)-q.predict(x)))),.01)
        base=Configured(d,np.zeros(S.labels),np.ones(S.leaves,dtype=bool))
        rare=RareHead(np.zeros((S.p,KOLD+KNEW),dtype=np.float32),np.zeros(KOLD+KNEW,dtype=np.float32),
             np.array([3],dtype=np.int32),np.zeros((1,KEEP),dtype=np.int32),np.zeros((1,KEEP),dtype=np.float32),
             np.array([5.],dtype=np.float32),np.zeros(1),np.ones(1))
        m=Hybrid(base,rare,np.array([2.]))
        p=m.predict(x);b=base.predict(x)
        keep=np.arange(S.labels)!=3
        self.assertTrue(np.array_equal(p[:,keep],b[:,keep]));self.assertTrue(p[:,3].all())
        self.assertLess(m.bytes,MEMORY_BUDGET)
if __name__=="__main__":unittest.main()
