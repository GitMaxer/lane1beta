import unittest
import numpy as np
from experiment_a2 import *

class A2Tests(unittest.TestCase):
    def test_disjoint_and_anti_leak(self):
        ds,_=make_world(137,"additive","confounded")
        sets={k:set(map(tuple,v[2]))for k,v in ds.items()}
        for i,k in enumerate(sets):
            for l in list(sets)[i+1:]:self.assertFalse(sets[k]&sets[l])
        for k in ("old_train","new_train","old_val","new_val"):
            self.assertTrue(all(c[0]!=0 or c[1]==0 for c in sets[k]))
        for k in ("witness_a","witness_b"):
            self.assertGreaterEqual(sum(c[0]==0 and c[1]!=0 for c in sets[k]),12)
        self.assertTrue(all(sum(v>=OLD_LEVELS for v in c)>=3 for c in sets["high_order"]))

    def test_evidence_confirmation(self):
        ds,oracle=make_world(137,"additive","confounded")
        y=np.concatenate((ds["old_train"][1],ds["new_train"][1]))
        self.assertIn((0,6),learned_edges(y))
        groups=[(ds[k][3],ds[k][1])for k in ("witness_a","witness_b")]
        e,r=confirmed_edges(y,groups)
        self.assertNotIn((0,6),e)
        witness=next(q for q in r if q["edge"]==[0,6])
        self.assertTrue(all(q["violations"]>=12 for q in witness["witness"]))
        with self.assertRaises(ValueError):confirmed_edges(y,[groups[0],groups[0]])

    def test_sparse_head_zero_suffix_preserves(self):
        rng=np.random.default_rng(4);z=rng.normal(size=(20,8));y=rng.normal(size=(20,3))
        head=fit_sparse(z,y,3,True)
        suffix=fit_sparse(z,y,2,False)
        self.assertTrue(np.array_equal(suffix.predict(np.zeros_like(z)),np.zeros_like(y)))
        self.assertFalse(head.weights.flags.writeable)
        self.assertEqual(head.indices.shape,(3,3))

    def test_adaptive_bank_prefix_and_revision(self):
        ds,_=make_world(137,"additive","balanced")
        xt,yt,*_=ds['old_train'];xv,yv,*_=ds['old_val'];xa,ya,*_=ds['new_train'];xav,yav,*_=ds['new_val']
        b=AxisBank((learn_dictionary(xt,K0,237),),(0.,))
        g,receipt=adaptive_append(b,xa,xav,xv,337)
        if g is None:g=b
        x=ds['old_test'][0];p,_=b.encode(x);q,_=g.encode(x)
        self.assertTrue(np.array_equal(p,q[:,:K0]))
        old=fit_sparse(b.encode(xt)[0],yt,OLD_SUPPORT,True)
        model,_,_=fit_local(g,old,xa,ya)
        frozen=LocalModel(b,old);mask=(q[:,K0:]==0).all(1)
        self.assertTrue(np.array_equal(model.predict(x)[mask],frozen.predict(x)[mask]))
        self.assertIs(model.old,old)

if __name__=="__main__":unittest.main()
