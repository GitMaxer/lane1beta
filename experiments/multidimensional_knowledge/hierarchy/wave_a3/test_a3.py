import unittest
import numpy as np
from experiment_a3 import *

class A3Test(unittest.TestCase):
    def test_covariance_rank_and_growth(self):
        ds,_=make_world(191,"additive","balanced")
        x,y,*_=ds["old_train"];a,b,*_=ds["new_train"]
        old=Stats.from_rows(design(x),y);new=Stats.from_rows(design(a),b)
        full=Stats(old.gram+new.gram,old.cross+new.cross)
        bank,_=initial_bank(old,12);grown,r=grow_bank(bank,full,12)
        z=ds["old_test"][0]
        self.assertEqual(bank.ids,grown.ids[:len(bank.ids)])
        self.assertTrue(np.array_equal(bank.axes,grown.axes[:,:len(bank.ids)]))
        self.assertTrue(np.array_equal(bank.encode(z),grown.encode(z)[:,:len(bank.ids)]))
        np.testing.assert_allclose(grown.axes.T@grown.axes,np.eye(len(grown.ids)),atol=2e-10)
    def test_weighted_rank_projection_and_protection(self):
        ds,_=make_world(191,"entangled","balanced")
        x,y,*_=ds["old_train"];a,b,*_=ds["new_train"]
        oldst=Stats.from_rows(design(x),y);newst=Stats.from_rows(design(a),b)
        full=Stats(oldst.gram+newst.gram,oldst.cross+newst.cross)
        bank,_=initial_bank(oldst,12);old=SemanticModel(bank,project_head(bank,reg_gram(oldst),oldst.cross))
        grown,_=grow_bank(bank,full,12);g=reg_gram(full);c=full.cross
        h=project_head(grown,g,c);np.testing.assert_allclose(grown.axes.T@(g@grown.axes@h-c),0,atol=1e-8)
        m,r=protected_head(grown,old,g,c,x[::2][:8],y.any(0))
        got=SemanticModel(grown,m).predict(x[::2][:8]);expected=old.predict(x[::2][:8])
        np.testing.assert_allclose(got[:,y.any(0)],expected[:,y.any(0)],atol=1e-9)
    def test_context_abstention_and_corrupt_evidence(self):
        rng=np.random.default_rng(1)
        x=rng.random((64,P));cent=context_fit(x,44)
        idx,gap=context_assign(x,cent);self.assertEqual(idx.shape,(64,))
        pred=np.zeros((64,3),dtype=bool);pred[:,0]=True
        glob,ctx,covered=context_close(pred,x,(),{i:((0,1),)for i in range(CONTEXTS)},cent,2.)
        self.assertFalse(covered.any());self.assertTrue(np.array_equal(glob,ctx))
        ds,_=make_world(191,"additive","confounded")
        y=np.concatenate((ds["old_train"][1],ds["new_train"][1]))
        wg=[(ds[k][3],ds[k][1])for k in ("witness_a","witness_b")]
        e,_=confirmed_edges(y,wg);chosen=sorted(e)[0]
        corrupt=wg[1][1].copy();corrupt[corrupt[:,chosen[0]]==1,chosen[1]]=0
        alt,_=confirmed_edges(y,[wg[0],(wg[1][0],corrupt)])
        self.assertNotIn(chosen,alt)
    def test_shift_and_selective(self):
        rng=np.random.default_rng(3);x=rng.random((4,P));y=rng.integers(0,2,size=(4,LABELS))
        self.assertTrue(np.array_equal(drift(x,10),drift(x,10)))
        self.assertFalse(np.array_equal(x,drift(x,10)))
        scores=y.astype(float);r=selective(scores,y,.5,.1)
        self.assertEqual(r["coverage"],1.);self.assertEqual(r["full_exact"],1.)
if __name__=="__main__":unittest.main()
