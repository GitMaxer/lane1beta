import unittest
import numpy as np
from dataclasses import replace
from self_organizing_context import (LifePolicy,SelfOrganizingContexts,HybridRowEngrams,
                                    LifeEvent,cone_witness)
from contextual_engrams import FALLBACK

A=np.array([.5,.5,0.,0.],np.float32)
B=np.array([0.,0.,.5,.5],np.float32)
M=A+B
C=np.array([.5,0.,0.,.5],np.float32)
BASE=np.full((10,4),.25,np.float32)
CA=np.array([1.,-1.,-1.,-1.],np.float32)
CB=np.array([-1.,1.,-1.,-1.],np.float32)
CM=np.array([-1.,-1.,1.,-1.],np.float32)


def observe(c,x,credit=CA,cue=0,store=None):
    safe=store.safe_pairs(c) if store is not None else ()
    d=c.recognize(x,learn=True,safe_pairs=safe)
    transfers=store.apply_events(d.events,c.active) if store is not None else ()
    c.settle(d,cue,credit)
    return d,transfers


class LifecycleTests(unittest.TestCase):
    def test_cold_mixture_retires_and_pure_slots_recover(self):
        c=SelfOrganizingContexts(4)
        s=HybridRowEngrams(BASE)
        observe(c,M,store=s)
        m,_=observe(c,M,store=s)
        self.assertEqual(m.reason,"admitted")
        x=BASE.copy();x[0]=[.7,.1,.1,.1];s.commit(m.bank,x)
        observe(c,A,store=s);a,_=observe(c,A,store=s)
        observe(c,B,store=s);b,trans=observe(c,B,store=s)
        self.assertTrue(any(e.kind=="retire" and e.uid==m.uid for e in b.events))
        self.assertTrue(any(t.kind=="quarantine" and t.uid==m.uid and t.l1>0 for t in trans))
        self.assertEqual(len(c.active),2)
        self.assertNotEqual(c.recognize(A).bank,c.recognize(B).bank)
        self.assertEqual(c.recognize(M).bank,FALLBACK)
        np.testing.assert_array_equal(s.materialize(c.recognize(B).bank),BASE)
        self.assertIn(m.uid,s.archives)
        digest=(c.digest(),s.digest())
        c.recognize(M);c.recognize(A);c.recognize(B)
        self.assertEqual((c.digest(),s.digest()),digest)

    def test_teacher_qualified_composite_restores_own_uid(self):
        p=LifePolicy(slots=3,teacher_min=2,composite_keys=2)
        c=SelfOrganizingContexts(4,p);s=HybridRowEngrams(BASE,p)
        observe(c,M,CM,0,s);m,_=observe(c,M,CM,1,s)
        x=BASE.copy();x[2]=[.1,.1,.7,.1];s.commit(m.bank,x)
        for k in range(2):
            for _ in range(2):observe(c,A,CA,k,s);observe(c,B,CB,k,s)
        self.assertIn(m.uid,s.archives)
        self.assertEqual(c.recognize(M).bank,FALLBACK)
        for k in range(2):
            for _ in range(2):observe(c,M,CM,k,s)
        d,t=observe(c,M,CM,0,s)
        self.assertTrue(d.composite);self.assertEqual(d.uid,m.uid)
        self.assertGreaterEqual(d.bank,0)
        np.testing.assert_array_equal(s.materialize(d.bank),x)
        self.assertEqual(len(c.active),3)

    def test_geometry_only_rejects_composite_and_no_cone_control(self):
        p=LifePolicy(slots=3)
        for decompose,expected in ((True,FALLBACK),(False,2)):
            c=SelfOrganizingContexts(4,p,decompose=decompose,teacher=False)
            for x in (A,A,B,B,M,M):observe(c,x)
            self.assertEqual(c.recognize(M).bank,expected)

    def test_capacity_stale_quarantine_and_reactivation(self):
        p=LifePolicy(slots=1,stale_after=3,candidate_ttl=24)
        c=SelfOrganizingContexts(4,p);s=HybridRowEngrams(BASE,p)
        observe(c,A,store=s);a,_=observe(c,A,store=s)
        x=BASE.copy();x[0]=[.4,.2,.2,.2];s.commit(a.bank,x)
        for _ in range(4):observe(c,B,CB,store=s)
        self.assertIn(a.uid,s.archives)
        for _ in range(4):d,t=observe(c,A,CA,store=s)
        self.assertEqual(d.uid,a.uid);self.assertEqual(d.bank,0)
        np.testing.assert_array_equal(s.materialize(0),x)
        self.assertNotIn(a.uid,s.archives)

    def test_exact_hybrid_switch_and_archive_generation_guard(self):
        p=LifePolicy()
        s=HybridRowEngrams(BASE,p);dense=HybridRowEngrams(BASE,p,force="dense")
        for store in (s,dense):store.apply_events((LifeEvent("admit",0,0),),{0:0})
        x=BASE.copy();x[0]=[.4,.2,.2,.2]
        s.commit(0,x);dense.commit(0,x)
        self.assertEqual(s.encoding(0),"sparse")
        self.assertLess(s.overlay_bytes,dense.overlay_bytes)
        x[:]=[.4,.2,.2,.2]
        s.commit(0,x);dense.commit(0,x)
        self.assertEqual(s.encoding(0),"dense")
        np.testing.assert_array_equal(s.materialize(0).view(np.uint32),dense.materialize(0).view(np.uint32))
        s.apply_events((LifeEvent("retire",0,0),LifeEvent("admit",1,0)),{0:1})
        np.testing.assert_array_equal(s.materialize(0),BASE)
        s.apply_events((LifeEvent("retire",1,0),LifeEvent("admit",0,0)),{0:0})
        np.testing.assert_array_equal(s.materialize(0),x)
        with self.assertRaises(AssertionError):s.apply_events((LifeEvent("admit",2,0),),{0:2})

    def test_exact_merge_refuses_unequal_weights(self):
        s=HybridRowEngrams(BASE)
        s.apply_events((LifeEvent("admit",0,0),LifeEvent("admit",1,1)),{0:0,1:1})
        x=BASE.copy();x[0]=[.4,.2,.2,.2];s.commit(1,x)
        with self.assertRaises(AssertionError):s.apply_events((LifeEvent("merge",1,1,0),),{0:0})
        s.commit(0,x)
        out=s.apply_events((LifeEvent("merge",1,1,0),),{0:0})
        self.assertEqual(out[0].kind,"exact_merge")
        np.testing.assert_array_equal(s.materialize(0),x)

    def test_causal_reward_order_expiry_and_cone(self):
        p=LifePolicy(candidate_ttl=2)
        c=SelfOrganizingContexts(4,p)
        d=c.recognize(A,learn=True)
        with self.assertRaises(ValueError):c.recognize(B,learn=True)
        c.settle(d,0,CA)
        with self.assertRaises(ValueError):c.settle(d,0,CA)
        for _ in range(4):observe(c,A*0)
        self.assertNotIn(d.uid,c.atoms)
        def unit(v):return v/np.linalg.norm(v)
        w=cone_witness(unit(M),unit(A),unit(B),p)
        self.assertIsNotNone(w);self.assertLess(w[0],1e-6)
        self.assertIsNone(cone_witness(unit(A),unit(A),unit(B),p))
