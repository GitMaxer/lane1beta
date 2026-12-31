import unittest
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.hmce.cross_family_topology import (Bank,Layout,features,_EDGE,_collect,_project,
                                    _project_records,choose)
from experiments.knowledge_core_unification.hmce.cross_family_probe import data,stats

class CrossFamily(unittest.TestCase):
    def setUp(self):
        self.pairs,self.rows=data(9301,'cross')
    def test_mask_requires_two_same_ticks(self):
        values=np.zeros((4,64));known=np.zeros_like(values,bool)
        known[:2,0]=True;known[2:,8]=True
        values[:2,0]=[1,-1];values[2:,8]=[1,-1]
        a,k,c,m=features(values,known);e=_EDGE[0,8]
        self.assertFalse(k[e]);self.assertTrue(m[0] and m[8])
        np.testing.assert_array_equal(a[e],0.)
        known[:,8]=True
        a,k,_,_=features(values,known);self.assertTrue(k[e])
    def test_covariance_not_independent_marginal(self):
        values=np.zeros((4,64));known=np.zeros_like(values,bool)
        known[:,[0,8]]=True
        values[:,0]=[1,-1,1,-1];values[:,8]=values[:,0]
        a,k,c,m=features(values,known);values[:,8]*=-1
        b,l,d,n=features(values,known);np.testing.assert_array_equal(c,d)
        np.testing.assert_array_equal(m,n);np.testing.assert_array_equal(k,l)
        self.assertGreater(a[_EDGE[0,8],0],.7);self.assertLess(b[_EDGE[0,8],0],-.7)
    def test_selected_sparse_vs_dense_oracle(self):
        layout=choose(self.rows['fit'],'global',8)
        dense=_collect(self.rows['held'][:6]);a,k=_project(dense,layout)
        # Dense collector canonicalizes order by (label,group).
        ordered=tuple(sorted(self.rows['held'][:6],key=lambda r:(r[0],r[1])))
        _,b,l,_,_=_project_records(ordered,layout)
        np.testing.assert_array_equal(k,l);np.testing.assert_allclose(a,b,rtol=0,atol=2e-15)
    def test_fixed_typed_layout_and_degree(self):
        p=choose(self.rows['fit'],'global',8);q=choose(tuple(reversed(self.rows['fit'])),'global',8)
        self.assertEqual(p.pin,q.pin);self.assertEqual(p.typed_slots,q.typed_slots)
        self.assertEqual(len(p.slots),8)
        self.assertEqual({(i,j)for i,j,_ in p.slots},{(i,j)for i,j,_ in self.pairs})
        counts=np.bincount([v for i,j,_ in p.slots for v in (i,j)],minlength=64)
        self.assertLessEqual(counts.max(),2)
        with self.assertRaises(ValueError):Layout(((0,8,0),(0,8,0)),8,'global')
        with self.assertRaises(ValueError):Layout(((8,0,0),),8,'global')
        with self.assertRaises(ValueError):choose(self.rows['fit'],'global',65)
    def test_calibration_disjoint_groups_and_content(self):
        b=Bank.fit(self.rows['fit'],'global')
        name,group,x,k=self.rows['fit'][0]
        with self.assertRaises(ValueError):b.calibrate((self.rows['fit'][0],),self.rows['cal_neg'])
        with self.assertRaises(ValueError):b.calibrate(((name,'copied',x,k),),self.rows['cal_neg'])
        with self.assertRaises(ValueError):Bank.fit((self.rows['fit'][0],self.rows['fit'][0]))
        b=b.calibrate(self.rows['cal'],self.rows['cal_neg'])
        with self.assertRaises(ValueError):b.evaluate(self.rows['cal'])
        with self.assertRaises(ValueError):b.evaluate(((name,'copied-again',x,k),))
    def test_fresh_group_classification_and_negatives(self):
        b=Bank.fit(self.rows['fit'],'global').calibrate(self.rows['cal'],self.rows['cal_neg'])
        s=stats(b.evaluate(self.rows['held']));self.assertEqual(s['wrong'],0);self.assertGreaterEqual(s['correct'],60)
        s=stats(b.evaluate(self.rows['held_neg']));self.assertEqual(s['refused'],s['n'])
        with self.assertRaises(ValueError):b.means[0,0]=99
        _,_,x,k=self.rows['held'][0];r=b.read(x,k)
        self.assertEqual(r.candidate,b.evaluate(self.rows['held'][:1])[0][1]);self.assertFalse(r.execution_permitted)
    def test_no_grant_and_unknown(self):
        b=Bank.fit(self.rows['fit'],'global')
        _,_,x,k=self.rows['held'][0];self.assertIsNone(b.read(x,k).candidate)
        b=b.calibrate(self.rows['cal'],self.rows['cal_neg'])
        r=b.read(np.zeros((8,64)),np.zeros((8,64),bool))
        self.assertEqual(r.status,'no_overlap');self.assertIsNone(r.candidate);self.assertFalse(r.execution_permitted)

if __name__=='__main__':unittest.main()
