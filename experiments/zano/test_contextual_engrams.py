import unittest
import numpy as np
from contextual_engrams import (FALLBACK,ContextPolicy,RecurrentContexts,
                                  RowEngrams,RewardTrust,RewardPolicy)


A=np.array([.4,.4,0.,0.],np.float32)
B=np.array([0.,0.,.4,.4],np.float32)
M=A+B
BASE=np.full((6,4),.25,np.float32)


class ContextTests(unittest.TestCase):
    def test_interleaved_provisional_admission_and_frozen_eval(self):
        r=RecurrentContexts(4)
        self.assertEqual(r.recognize(A,learn=True).reason,"provisional")
        self.assertEqual(r.recognize(B,learn=True).reason,"provisional")
        self.assertEqual(r.recognize(A*.7,learn=True).bank,0)
        self.assertEqual(r.recognize(B*.6,learn=True).bank,1)
        digest=r.digest()
        for x,key in ((A,0),(B,1),(M,FALLBACK),(A*0,FALLBACK)):
            self.assertEqual(r.recognize(x).bank,key)
        self.assertEqual(r.digest(),digest)
        self.assertEqual(len(r.prototypes),2)
        self.assertEqual(r.retained_bytes,32)

    def test_ambiguity_and_capacity(self):
        r=RecurrentContexts(4,ContextPolicy(max_contexts=1))
        r.recognize(A,learn=True);r.recognize(A,learn=True)
        for x,reason in ((B,"capacity"),(M,"ambiguous"),(A*0,"silent")):
            d=r.recognize(x,learn=True)
            self.assertEqual(d.bank,FALLBACK);self.assertEqual(d.reason,reason)
        self.assertEqual(len(r.prototypes),1)
        with self.assertRaises(ValueError):r.recognize(A.astype(np.float64))
        with self.assertRaises(ValueError):r.recognize(A*np.nan)

    def test_exact_sparse_dense_reconstruction_and_isolation(self):
        sparse=RowEngrams(BASE);dense=RowEngrams(BASE,dense=True)
        x=BASE.copy();x[1]=[.4,.2,.2,.2]
        y=BASE.copy();y[4]=[.1,.3,.3,.3]
        for k,w in ((0,x),(1,y),(FALLBACK,BASE)):
            for s in (sparse,dense):
                s.commit(k,w)
                np.testing.assert_array_equal(s.materialize(k).view(np.uint32),w.view(np.uint32))
        self.assertLess(sparse.overlay_bytes,dense.overlay_bytes)
        d=sparse.digest()
        sparse.materialize(0).fill(0)
        self.assertEqual(sparse.digest(),d)
        np.testing.assert_array_equal(sparse.materialize(1),y)
        np.testing.assert_array_equal(sparse.base,BASE)

    def test_capped_top_drift_and_support(self):
        s=RowEngrams(BASE,row_cap=1)
        x=BASE.copy();x[1]=[.4,.2,.2,.2];x[2]=[.5,.1,.2,.2]
        r=s.commit(0,x)
        self.assertEqual((r.changed_rows,r.stored_rows,r.discarded_rows),(2,1,1))
        self.assertAlmostEqual(r.discarded_l1,.3,places=6)
        np.testing.assert_array_equal(s.materialize(0)[2],x[2])
        np.testing.assert_array_equal(s.materialize(0)[1],BASE[1])
        digest=s.digest()
        x[0]=[0.,.5,.25,.25]
        with self.assertRaises(ValueError):s.commit(0,x)
        self.assertEqual(s.digest(),digest)
        with self.assertRaises(ValueError):s.materialize(2)

    def test_reward_trust_is_context_local_and_bounded(self):
        t=RewardTrust(4,RewardPolicy(capacity=2))
        a=np.array([1.,-1.,0.,0.],np.float32);b=-a
        self.assertEqual(t.observe(0,3,a),(1.,"new"))
        self.assertEqual(t.observe(0,3,a),(1.,"consistent"))
        self.assertEqual(t.observe(1,3,b),(1.,"new"))
        self.assertEqual(t.observe(0,3,b),(.15,"challenge"))
        self.assertEqual(t.observe(0,3,a),(1.,"consistent"))
        self.assertEqual(t.observe(0,3,b),(.15,"challenge"))
        self.assertEqual(t.observe(0,3,b),(1.,"confirmed_change"))
        t.observe(0,4,a)
        self.assertEqual(len(t.keys),2)
        self.assertNotIn((1,3),t.keys)
        self.assertEqual(t.observe(1,None,a),(1.,"unkeyed"))
