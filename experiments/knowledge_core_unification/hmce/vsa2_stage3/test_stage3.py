import unittest
from dataclasses import replace
import numpy as np
from .distributed import Memory,Witness,learn_theta,unit
from .benchmark import experiment
from .adapter import to_hkb,from_hkb
from .producer import fit
from .corpus import rows
from ..vsa2_microzones.geometry import Geometry,Typed64,encode,decode

class Stage3(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(42);self.width=256;self.d=128
        self.p=self.rng.permutation(self.d);self.phase=self.v()
        pairs=[(str(i),x,self.trans(x)) for i in range(12) if (x:=self.v()) is not None]
        self.theta=learn_theta(self.width,('A','B'),('role',),{'role':pairs},7)
        self.m=Memory(self.theta)
    def v(self):return unit(np.exp(1j*self.rng.uniform(-np.pi,np.pi,self.d)))
    def trans(self,x):return unit(x[self.p]*self.phase)
    def add(self,i,**kw):
        x=self.v();w=Witness('A','role',str(i),'source-'+str(i),x,self.trans(x),**kw)
        return w,self.m.acquire(w)
    def test_role_fit(self):
        self.assertTrue(np.array_equal(self.theta.perm('role'),self.p))
        with self.assertRaises(ValueError):self.theta.permutations[0,0]=1
    def test_unknown_two_groups(self):
        x=self.v();self.assertIsNone(self.m.read(x,'A','role').inferred)
        self.add(1);self.assertIsNone(self.m.read(x,'A','role').inferred)
        self.add(2);r=self.m.read(x,'A','role');self.assertTrue(np.allclose(r.inferred,self.trans(x),atol=1e-5))
        self.assertFalse(r.factual_mask.any());self.assertEqual(len(r.inference_pins),2)
        self.assertIsNone(self.m.read(x,'B','role').inferred)
    def test_source_duplication_and_revocation(self):
        w,ok=self.add(1);self.assertTrue(ok);old=self.m.pin
        self.assertFalse(self.m.acquire(replace(w,group='other',source='different')))
        self.assertFalse(self.m.acquire(replace(w,group='other',y=self.v())))
        self.assertEqual(self.m.pin,old)
        self.assertTrue(self.m.revoke(w.pin));self.assertFalse(self.m.acquire(w))
        self.assertFalse(self.m.revoke(w.pin))
    def test_self_never_writes(self):
        pin=self.m.pin;_,ok=self.add(1,origin='prediction');self.assertFalse(ok);self.assertEqual(pin,self.m.pin)
    def test_separate_provenance(self):
        w,_=self.add(1);self.add(2)
        r=self.m.read(w.x,'A','role')
        self.assertTrue(r.factual_mask.all());self.assertEqual(r.source_pins,(w.pin,))
        self.assertTrue(r.inferred_mask.all());self.assertFalse(r.execution_permitted)
        r2=self.m.read(w.x,'A','role',cue_origin='inferred')
        self.assertFalse(r2.factual_mask.any());self.assertTrue(r2.inferred_mask.all())
        self.assertEqual(r2.cue_origin,'inferred')
        inv=self.m.read(r.inferred,'A','role',inverse=True)
        self.assertTrue(np.allclose(inv.inferred,w.x,atol=2e-6))
    def test_pack_reopen_exact(self):
        w,_=self.add(1);self.add(2);self.add(3);self.m.revoke(w.pin)
        blob=self.m.payload();m=Memory.from_payload(self.theta,blob)
        self.assertEqual(m.pin,self.m.pin);self.assertEqual(m.payload(),blob)
        x=self.v();self.assertTrue(np.array_equal(m.read(x,'A','role').inferred,self.m.read(x,'A','role').inferred))
        self.assertEqual(m._exact_index,self.m._exact_index)
        with self.assertRaises(ValueError):Memory.from_payload(self.theta,blob[:-1])
    def test_conflict(self):
        w,_=self.add(1);self.add(2)
        x=self.v();self.assertTrue(self.m.acquire(Witness('A','role','3','third',x,-self.trans(x))))
        self.assertIsNone(self.m.read(self.v(),'A','role').inferred)
    def test_adapter(self):
        k=np.zeros(64,bool);k[:3]=True;l=np.full(64,-1);l[:3]=[0,20,63]
        w=np.zeros((64,3));w[:3]=[[0,1,0],[.5,0,.5],[1,0,0]];r=np.zeros(64);r[:3]=.8
        m=Typed64(Geometry(),l,w,r,k);a=to_hkb(encode(m,256))
        self.assertTrue(np.allclose(a.blocks[:3,1:],w[:3],atol=1e-6))
        self.assertTrue(np.array_equal(decode(from_hkb(a)).level,l))
        self.assertTrue(np.allclose(decode(from_hkb(a)).occupancy,w,atol=1e-6))
        with self.assertRaises(ValueError):from_hkb(replace(a,version='wrong'))
        with self.assertRaises(ValueError):from_hkb(replace(a,blocks=np.ones((64,4))))
    def test_five_vertices_not_silently_rebinned(self):
        k=np.zeros(64,bool);k[0]=True;l=np.full(64,-1);l[0]=0
        w=np.zeros((64,5));w[0,2]=1;r=k.astype(float)
        with self.assertRaises(ValueError):to_hkb(encode(Typed64(Geometry(5),l,w,r,k),512))
    def test_corpus(self):
        rr=list(rows());self.assertEqual(len(rr),1056)
        for split in ('fit','cal','held'):
            self.assertEqual(len({r['axis'] for r in rr if r['split']==split and r['axis']>=0}),64)
        self.assertEqual(len(set(r['text'] for r in rr)),len(rr))
        sets=[{r['group'] for r in rr if r['split']==s} for s in ('fit','cal','held')]
        self.assertFalse(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    def test_producer_no_facts(self):
        x=np.tile(np.eye(256), (2,1));y=np.tile(np.arange(256),2)
        p=fit(x,y,tuple(map(str,range(len(x)))),np.eye(256),np.arange(256))
        r=p.propose(x[2]);self.assertEqual(r['axis'],0);self.assertEqual(r['state'],2)
        self.assertTrue(r['admitted']);self.assertFalse(any(r['factual_known_mask']));self.assertFalse(any(r['ordinal_known_mask']))
        self.assertEqual(len(r['hypotheses']),5)
    def test_held_composition_counterfactual(self):
        for width in (256,512):
            r=experiment(8311,width)
            self.assertEqual(r['composition']['distributed']['correct'],24)
            self.assertEqual(r['composition']['flat_phase_table']['correct'],24)
            self.assertTrue(r['counterfactual']['fixed_theta'])
            self.assertTrue(r['duplicate_refused'])
            self.assertEqual(r['corruption_stress'][-1]['accepted'],0)
if __name__=='__main__':unittest.main()
