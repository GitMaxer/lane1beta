import json
import unittest
import numpy as np
from ziwago.memory.native_knowledge_core import (
    Layout,HarmonicCode,NativeKnowledgeCore,CountSketchInteraction,Event,ROLES,PAIRS,
)
from ziwago.memory.native_knowledge_port import lanes,collapse,local_afferent,knowledge_session


def code(layout=Layout(),seed=13):
    rng=np.random.default_rng(seed)
    return HarmonicCode.from_fields(layout,[rng.normal(size=n) for n in layout.roles])

def plan(core,c,budget=None,energy=None,adaptive=True):
    return core.plan(c,energy or [1.]*core.zones,[.2]*core.zones,[.3,.5,.4,.1],budget or core.zones,adaptive=adaptive)

def event(c,t,z=0,spikes=4,tags=3,energy=.9,delivery=True):
    return Event(c.fingerprint,t,z,spikes,tags,energy,delivery)


class NativeKnowledgeCoreTests(unittest.TestCase):
    def test_exact_rotation_and_role_locality(self):
        for dims in ((24,24,16),(22,22,20),(20,20,24)):
            c=code(Layout(dims,256))
            for role in ROLES:
                b=c.bind(role,1);self.assertEqual(b.bind(role,-1).fingerprint,c.fingerprint)
                for i,r in enumerate(ROLES):
                    if role!=r:self.assertEqual(c.fields[i].tobytes(),b.fields[i].tobytes())
            with self.assertRaises(ValueError):c.fields[0][0]=42

    def test_count_sketch_direct_fft_exact_same_map(self):
        for w in (256,512):
            l=Layout(width=w);a,b=CountSketchInteraction(l,17,"direct"),CountSketchInteraction(l,17,"fft")
            for seed in range(5):
                c=code(l,seed)
                for k,(i,j) in enumerate(PAIRS):
                    x,y=a.pair(c.fields[i],c.fields[j],k),b.pair(c.fields[i],c.fields[j],k)
                    self.assertLess(float(np.max(abs(x-y))),2e-6)
                    (h,s),(hh,ss)=a.maps[k];explicit=np.zeros(len(x))
                    for q in range(len(h)):
                        for t in range(len(hh)):
                            explicit[(h[q]+hh[t])%len(x)]+=float(s[q]*ss[t]*c.fields[i][q]*c.fields[j][t])
                    np.testing.assert_allclose(x,explicit,atol=1e-6,rtol=0)

    def test_page_width_and_sparse_operator_budget(self):
        for w in (256,512):
            c=code(Layout(width=w));bank=NativeKnowledgeCore(4,c.layout)
            for active,n in (((),0),((0,),0),((0,2),1),((0,1,2),3)):
                x,k=bank.compose(c,active)
                self.assertEqual((x.nbytes,k),(4*w,n))
                for i in range(3):
                    self.assertEqual(bool(np.any(x[c.layout.slices[i]])),i in active)

    def test_acquire_recall_and_local_cas_revision(self):
        bank=NativeKnowledgeCore(2);c=code();d=code(seed=19)
        self.assertTrue(bank.acquire("old",c,plan(bank,c),event(c,1),protected=True))
        self.assertTrue(bank.acquire("new",d,plan(bank,d),event(d,2,z=1)))
        old,new=bank.pages[1],bank.pages[0]  # alphabetical new,old
        self.assertEqual(old.key,"old");self.assertEqual(new.key,"new")
        before=old.fingerprint
        r,_=bank.recall(d,plan(bank,d));self.assertEqual(r[0].page.key,"new")
        self.assertFalse(bank.acquire("old",c,plan(bank,c),event(c,3),role="object",expected_revision=0))
        changed=d.bind("relation",1)
        self.assertTrue(bank.acquire("new",changed,plan(bank,changed),event(changed,3,1),role="relation",expected_revision=0))
        p=bank.pages[0];self.assertEqual(p.revision,1)
        for i in (0,2,4): # object, context, object×context
            self.assertEqual(p.payload[p.layout.slices[i]].tobytes(),new.payload[p.layout.slices[i]].tobytes())
        self.assertEqual(bank.pages[1].fingerprint,before)
        self.assertEqual(bank.page_bytes,2*256*4)
        self.assertFalse(bank.acquire("new",changed,plan(bank,changed),event(changed,4,1),role="relation",expected_revision=0))
        self.assertEqual(bank.pages[0].fingerprint,p.fingerprint)

    def test_activation_separate_and_event_guard(self):
        bank=NativeKnowledgeCore(3);c=code();a=plan(bank,c,budget=2,energy=[1,0.,.8])
        self.assertEqual(a.zones,(0,2))
        self.assertFalse(bank.acquire("a",c,a,event(c,1,spikes=0)))
        self.assertFalse(bank.learn(a,event(c,1,tags=0)))
        self.assertTrue(bank.acquire("a",c,a,event(c,1)))
        old=bank.pages[0].fingerprint
        for t in range(2,8):self.assertTrue(bank.learn(plan(bank,c),event(c,t),reward=1.))
        self.assertEqual(bank.pages[0].fingerprint,old)
        self.assertNotEqual(float(bank._weights[0].sum()),0.)
        with self.assertRaises(ValueError):bank.learn(a,event(c,8))
        with self.assertRaises(ValueError):bank.learn(plan(bank,c),event(c,7))
        self.assertEqual(c.fingerprint,code().fingerprint)

    def test_checkpoint_roundtrip_and_corruption(self):
        bank=NativeKnowledgeCore(3,Layout(width=512),seed=47);c=code(bank.layout)
        bank.acquire("a",c,plan(bank,c),event(c,1))
        state=json.loads(json.dumps(bank.state()))
        other=NativeKnowledgeCore.from_state(state);self.assertEqual(other.fingerprint(),bank.fingerprint())
        state["pages"][0]["payload"][64]+=1.
        with self.assertRaises(ValueError):NativeKnowledgeCore.from_state(state)

    def test_capacity_never_evicts(self):
        bank=NativeKnowledgeCore(2,capacity=1);c=code()
        bank.acquire("first",c,plan(bank,c),event(c,1))
        before=bank.fingerprint()
        self.assertFalse(bank.acquire("second",c,plan(bank,c),event(c,2)))
        self.assertEqual(before,bank.fingerprint())

    def test_lanes_are_not_global_64d_and_flat_control(self):
        for dim in (256,512):
            bank=NativeKnowledgeCore(2,Layout(width=dim));c=code(bank.layout)
            x,_=bank.compose(c)
            separate=lanes(bank.layout,x,"source",.5);flat=collapse(separate)
            self.assertEqual(len(separate),len(flat));self.assertGreaterEqual(len(separate),6)
            self.assertGreater(len({p.values.tobytes() for p in separate}),3)
            self.assertEqual(len({p.values.tobytes() for p in flat}),1)
            self.assertEqual(local_afferent(None,0,x,0) is x,True)

    def test_owner_scope_and_exception_cleanup(self):
        from types import SimpleNamespace
        bank=NativeKnowledgeCore(2);c=code();owner=SimpleNamespace(moe_cortex=SimpleNamespace(n_columns=2))
        with self.assertRaisesRegex(RuntimeError,"abort"):
            with knowledge_session(owner,bank,c) as s:
                with self.assertRaises(RuntimeError):
                    s.learn_observed("bad")
                raise RuntimeError("abort")
        with knowledge_session(owner,bank,c) as s: pass
        self.assertEqual(s.learn_observed("bad"),"no_local_event")

if __name__=="__main__":unittest.main()
