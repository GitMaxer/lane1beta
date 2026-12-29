import unittest
import numpy as np
from experiment import *

class TestGeometry(unittest.TestCase):
    def test_composition_split(self):
        ds,_,_=make_world(71,"additive")
        combos={k:set(map(tuple,v[2])) for k,v in ds.items()}
        for i,k in enumerate(combos):
            for l in list(combos)[i+1:]:self.assertFalse(combos[k]&combos[l])
        self.assertTrue(all(sum(x>=OLD_LEVELS for x in c)>=3 for c in combos["new_composition"]))
        self.assertTrue(all(sum(x>=OLD_LEVELS for x in c)<=2 for c in combos["new_train"]))
        for k in ds:
            self.assertTrue((ds[k][1][:,:LEAVES].sum(1)==FACETS).all())

    def test_axis_growth_stable(self):
        ds,_,_=make_world(71,"additive")
        x=ds["old_train"][0];a=ds["new_train"][0];v=ds["old_val"][0]
        bank=AxisBank((learn_dictionary(x,8,1,iterations=12),),(0.,))
        old,_=bank.encode(v)
        updated,_=bank.append(a,v,4,2)
        new,_=updated.encode(v)
        self.assertTrue(np.array_equal(old,new[:,:8]))
        self.assertEqual(bank.axis_ids,updated.axis_ids[:8])
        self.assertTrue(np.array_equal(bank.dictionaries[0],updated.dictionaries[0]))
        with self.assertRaises(ValueError):bank.dictionaries[0][0,0]=2

    def test_hierarchy_and_revision(self):
        y=np.array([[1.,1.,0.],[1,1,1],[1,1,0],[1,1,1],[0,1,0],[0,1,1]])
        e=learned_edges(y);self.assertIn((0,1),e)
        self.assertTrue(close_membership(np.array([[True,False,False]]),e)[0,1])
        rng=np.random.default_rng(4);z=rng.normal(size=(6,4));s=Stats.from_rows(z,y)
        yy=y.copy();yy[2,0]=0
        r=s.revise(z[2],y[2],yy[2]);o=Stats.from_rows(z,yy)
        self.assertTrue(np.array_equal(r.gram,o.gram));np.testing.assert_allclose(r.cross,o.cross,atol=1e-12)
        np.testing.assert_allclose(r.solve(),o.solve(),atol=1e-12)

    def test_sparse_and_refusal(self):
        d=normalized_dict(np.ones((8,3)));x=np.ones((2,3))
        a=sparse_code(x,d,k=2);self.assertTrue(((a>0).sum(1)<=2).all())
        self.assertTrue(np.array_equal(a,sparse_code(x,d,k=2)))
        with self.assertRaises(ValueError):sparse_code(-x,d)
        with self.assertRaises(ValueError):sparse_code(x.copy()*float("nan"),d)

if __name__=="__main__":unittest.main()
