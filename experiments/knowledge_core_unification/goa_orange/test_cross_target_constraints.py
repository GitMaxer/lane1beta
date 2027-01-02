import unittest
from dataclasses import replace
import numpy as np
from .triangle_transport import triangle_cell,AffineImage,triangular_envelope
from .cross_target_constraints import decide_images,constraint_bank,decide_bounds,lp_none_certificate,decide_images_many

class ConstraintTests(unittest.TestCase):
    def test_conflicting_shared_source_proven_empty(self):
        c=triangle_cell(triangular_envelope(np.asarray([[.3,.3,.4]]),(0,)),'one')
        A=np.array([[1.],[0.]]);a=AffineImage(c,A,np.zeros(1));b=AffineImage(c,A,np.zeros(1))
        C=np.array([[-1.,0.],[0.,1.]]);t=np.array([-.05,-.05]);d=decide_images((a,b),C,t,rational_audit=True)
        self.assertEqual(d['joint'].status,'none_satisfy');self.assertEqual(d['joint'].certificate,(4,4));self.assertEqual(d['independent_chart'].status,'unresolved');self.assertEqual(d['independent_interval'].status,'unresolved')
        self.assertEqual(lp_none_certificate((a,b),C,t).status,'none_satisfy');self.assertEqual(lp_none_certificate((a,b),C,t,common_source=False).status,'unresolved')
    def test_all_and_unknown(self):
        c=triangle_cell(triangular_envelope(np.asarray([[.3,.3,.4]]),(0,)),'one');A=np.array([[1.],[0.]])
        a=AffineImage(c,A,np.zeros(1));b=AffineImage(c,A,np.zeros(1))
        C=np.eye(2);self.assertEqual(decide_images((a,b),C,[2.,2.])['joint'].status,'all_satisfy')
        self.assertEqual(decide_images((a,b),C,[0.,0.])['joint'].status,'unresolved')
    def test_distinct_source_identity_refused(self):
        q=triangular_envelope(np.asarray([[.3,.3,.4]]),(0,));a=AffineImage(triangle_cell(q,'one'),np.array([[1.],[0.]]),np.zeros(1));b=AffineImage(triangle_cell(q,'one'),np.array([[1.],[0.]]),np.zeros(1))
        with self.assertRaises(ValueError):decide_images((a,b),np.eye(2),[0.,0.])
    def test_invalid_and_near_boundary(self):
        with self.assertRaises(ValueError):constraint_bank(np.eye(2),[0.,np.nan])
        C=np.array([[1.,0.],[-1.,0.]]);t=np.array([.0,.0]);b=constraint_bank(C,t);d=decide_bounds(np.zeros(len(b.weights)),np.zeros(len(b.weights)),C,t,b,np.ones(2));self.assertEqual(d.status,'unresolved')
        with self.assertRaises(ValueError):decide_bounds(np.zeros(len(b.weights)),np.zeros(len(b.weights)),C,t,replace(b,thresholds=b.thresholds+1),np.ones(2))

    def test_batch_same_decisions(self):
        c=triangle_cell(triangular_envelope(np.asarray([[.3,.3,.4]]),(0,)),'one');A=np.array([[1.],[0.]])
        a=AffineImage(c,A,np.zeros(1));b=AffineImage(c,A,np.zeros(1));tasks=((np.eye(2),[2.,2.]),(np.eye(2),[0.,0.]),(np.array([[-1.,0.],[0.,1.]]),[-.05,-.05]))
        batch=decide_images_many((a,b),tasks);direct=tuple(decide_images((a,b),C,t)for C,t in tasks)
        for x,y in zip(batch,direct,strict=True):
            for k in x:self.assertEqual((x[k].status,x[k].certificate),(y[k].status,y[k].certificate))
