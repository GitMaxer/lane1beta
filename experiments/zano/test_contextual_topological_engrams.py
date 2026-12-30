import unittest
from dataclasses import replace
import numpy as np
from contextual_topological_engrams import (TopologyStore,PrefixCone,DonorRegistry,image_copy,same)
from self_organizing_context import LifeEvent,LifePolicy
from recurrent_neurogenesis import Nomination
from test_predictive_structural_intelligence import fixture


def base():
    t,w,g,z,zw,_=fixture()
    return (np.concatenate((z[0],t)),np.concatenate((zw[0],w)),
            np.concatenate((np.zeros_like(z[0]),g)),np.zeros((10,2),np.float32),
            np.zeros((10,2),np.float32))


class TopologyTests(unittest.TestCase):
    def test_exact_row_pool_and_isolation(self):
        im=base();s=TopologyStore(im,5);d=TopologyStore(im,5,dense=True)
        for bank in (s,d):
            bank.transfer((LifeEvent("admit",10,0),LifeEvent("admit",11,1)),{0:10,1:11})
        x=image_copy(im);x[0][5,0]=4;x[2][5,0]=1;x[1][5]=(.4,.6)
        x[3][5]=(.02,-.02);x[4][5]=(.02,.02)
        for bank in (s,d):
            bank.commit(10,x);bank.commit(11,x)
        self.assertEqual(s.shared_rows,1);self.assertLess(s.retained_bytes,d.retained_bytes)
        self.assertEqual(s.digest(),d.digest())
        y=s.materialize(10);y[0][5,0]=2;y[2][5,0]+=1;y[3][5]=0
        s.commit(10,y);d.commit(10,y)
        self.assertTrue(same(s.materialize(11),x));self.assertEqual(s.digest(),d.digest())
        y[1][:]=0
        self.assertTrue(same(s.materialize(11),x))
        self.assertEqual(s.shared_rows,0)

    def test_quarantine_reuse_restore_and_eviction(self):
        s=TopologyStore(base(),5,replace(LifePolicy(),archive_limit=1))
        s.transfer((LifeEvent("admit",0,0),),{0:0})
        x=s.materialize(0);x[0][5,0]=4;x[2][5,0]=1;s.commit(0,x)
        s.transfer((LifeEvent("retire",0,0),LifeEvent("admit",1,0)),{0:1})
        self.assertTrue(same(s.materialize(1),s.base))
        with self.assertRaises(ValueError):s.commit(0,x)
        e=s.transfer((LifeEvent("admit",0,1),),{0:1,1:0})
        self.assertTrue(e[0].restored);self.assertTrue(same(s.materialize(0),x))
        s.transfer((LifeEvent("retire",0,1),LifeEvent("retire",1,0)),{})
        with self.assertRaises(ValueError):s.materialize(0)
        self.assertNotIn(0,s.banks);self.assertEqual(len(s.pool),0)

    def test_invalid_images_rejected(self):
        s=TopologyStore(base(),5);x=s.materialize(-1);x[0][0,0]=4
        with self.assertRaises(ValueError):s.commit(-1,x)
        x=s.materialize(-1);x[1][5]=[0.,1.];x[3][5,0]=.1
        with self.assertRaises(ValueError):s.commit(-1,x)

    def test_nonzero_boundary_causal_cone(self):
        c=PrefixCone(*fixture());p=((),());credit=(0.,0.,0.,0.,1.)
        self.assertTrue(c.from_state(9,p,credit,(0.,0.,0.,0.,0.)).no_credit_influence)
        self.assertFalse(c.from_state(9,p,credit,(1.,0.,0.,0.,0.)).no_credit_influence)
        self.assertTrue(c.from_state(9,p,credit,(0.,0.,0.,1.,0.)).no_credit_influence)

    def test_donors_only_prioritize_locally_justified_candidates(self):
        r=DonorRegistry(2)
        a=Nomination(0,4,0,0,0,"replace",1.,3,1.,2)
        b=replace(a,source=1,target=3)
        r.observe(2,b)
        self.assertEqual(r.candidates(3,[a,b]),[(b,(2,)),(a,())])
        self.assertEqual(r.candidates(3,[a]),[(a,())])
        self.assertEqual(r.candidates(2,[a,b]),[(a,()),(b,())])
        r.forget(2);self.assertEqual(r.candidates(3,[a,b]),[(a,()),(b,())])
