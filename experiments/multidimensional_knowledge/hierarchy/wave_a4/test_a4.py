import unittest
import numpy as np
from experiment_a4 import *

class A4Test(unittest.TestCase):
    def test_scale_and_split_balance(self):
        self.assertEqual(TIERS["large"].labels,1184)
        s=TIERS["small"]
        a=make_world(s,211,"additive","balanced","stationary")
        b=make_world(s,211,"additive","new_heavy","stationary")
        c=make_world(s,211,"additive","balanced","nonstationary")
        self.assertTrue(np.array_equal(a["old_train"][0],b["old_train"][0]))
        self.assertTrue(np.array_equal(a["new_train"][0],b["new_train"][0][:len(a["new_train"][0])]))
        self.assertTrue(np.array_equal(a["old_train"][0],c["old_train"][0]))
        self.assertFalse(np.array_equal(a["new_train"][0],c["new_train"][0]))
        sets={k:set(map(tuple,v[2]))for k,v in a.items()if k!="old_shift"}
        for i,k in enumerate(sets):
            for l in list(sets)[i+1:]:self.assertFalse(sets[k]&sets[l])
        self.assertTrue(all(sum(v>=s.old_levels for v in x)>=4 for x in sets["high_order"]))
    def test_storage_and_growth_exact(self):
        s=TIERS["small"];rows=make_world(s,211,"additive","balanced","stationary")
        x,y,_=rows["old_train"];a,b,_=rows["new_train"]
        old=build_stats((x,y));new=build_stats((a,b));full=add_stats(old,new)
        bank,_=initial(old,12);grown,_=grow(bank,full,12)
        z=rows["old_test"][0]
        self.assertEqual(bank.ids,grown.ids[:len(bank.ids)])
        self.assertTrue(np.array_equal(bank.axes,grown.axes[:,:len(bank.ids)]))
        self.assertTrue(np.array_equal(bank.encode(z),grown.encode(z)[:,:len(bank.ids)]))
        np.testing.assert_allclose(grown.axes.T@grown.axes,np.eye(len(grown.ids)),atol=2e-8)
    def test_evidence_and_revision(self):
        y=np.array([[1,1,0],[1,1,1],[1,1,0],[1,1,1],[0,1,0],[0,1,1]],dtype=bool)
        n,c=sparse_counts(y);np.testing.assert_array_equal(c,y.astype(int).T@y.astype(int))
        pred=np.array([[True,False,False]]);self.assertEqual(close(pred,np.array([[0,1]])).tolist(),[[True,True,False]])
        x=np.random.default_rng(1).normal(size=(6,3));st=build_stats((x,y))
        nx=x[1]*.9;ny=y[1].copy();ny[0]=False
        new=revise(st,x[1],y[1],nx,ny)
        xx=x.copy();yy=y.copy();xx[1]=nx;yy[1]=ny;oracle=build_stats((xx,yy),block=2)
        np.testing.assert_allclose(new[0],oracle[0],atol=1e-12);np.testing.assert_allclose(new[1],oracle[1],atol=1e-12)
if __name__=="__main__":unittest.main()
