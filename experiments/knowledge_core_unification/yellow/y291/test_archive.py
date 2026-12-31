import unittest
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,report
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y286.bridge import qualified
from .qualified_archive import Archive,ReadPlan
class Tests(unittest.TestCase):
    def setUp(self):
        self.w=world(72999,8);self.m=Memory.acquire(self.w.body,('sense',),width=256,seed=1)
        self.s=list(self.w.states)[0];self.k=(*HOME,'sense','agent',self.s,'patient');self.p,self.pins=qualified(self.m,self.k)
        self.a=Archive(self.m,'native','encoder');self.raw=np.ones((3,128),dtype='<f4');self.raw[0]=0
        self.gated=np.zeros((3,256),dtype='<f4');self.gated[2]=1;self.count=np.array([0,0,1],dtype='u1')
        self.meta=dict(owner='native',source=self.s,encoder='encoder',pins=self.pins)
        self.row=(self.meta,self.raw,self.gated,self.count,'audited-fixture')
    def test_scoped_plan(self):
        r,=self.a.admit(self.k,0,self.p,self.pins,[self.row],expected_root=self.a.root)
        p=self.a.issue();xs=self.a.read([(self.k,r,t) for t in range(3)],p)
        self.assertEqual([x.kind for x in xs],['raw_silence','recurrent_only','zonal_observation'])
        self.assertTrue(all(not x.new_fact_authority for x in xs))
        self.assertTrue(all(not x.raw.flags.writeable for x in xs))
        with self.assertRaises(ValueError):self.a.read([(self.k,r,0)],ReadPlan(p.generation,p.epoch,p.root))
        with self.assertRaises(ValueError):self.a.read([(self.k,r,0),(self.k,r,3)],p)
        root=self.a.root
        with self.assertRaises(ValueError):self.a.admit(self.k,1,self.p,self.pins,[self.row,self.row],expected_root=root)
        self.assertEqual(root,self.a.root);self.a.read([(self.k,r,1)],p)
    def test_source_revision(self):
        r,=self.a.admit(self.k,0,self.p,self.pins,[self.row],expected_root=self.a.root);p=self.a.issue()
        self.w.body.write(report('obs-'+self.s,'red',self.s,self.w.states[self.s],revision=1),expected_prior=0)
        with self.assertRaises(ValueError):self.a.read([(self.k,r,0)],p)
        m=self.m.refresh();self.assertEqual(self.a.refresh(m)['revoked'],1)
        with self.assertRaises(ValueError):self.a.read([(self.k,r,0)],self.a.issue())
        with self.assertRaises(ValueError):self.a.admit(self.k,1,self.p,self.pins,[self.row],expected_root=self.a.root)
        p2,pins2=qualified(m,self.k);row=({**self.meta,'pins':pins2},self.raw,self.gated,self.count,'new-external-fixture')
        new,=self.a.admit(self.k,1,p2,pins2,[row],expected_root=self.a.root)
        self.assertNotEqual(new,r);self.a.read([(self.k,new,1)],self.a.issue())
