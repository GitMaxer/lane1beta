import hashlib
import unittest
import numpy as np
from fiber import *

def source(sid="hold0"):
    raw="scene2 gamma gives delta"
    return Source(sid,0,raw,(22,3,8,4),(3,4),hashlib.sha256(raw.encode()).hexdigest(),
                  np.ones(W),np.stack([np.arange(1,W+1),np.arange(W,0,-1)]),np.ones(W))

def trace(action=None):
    s=source();a=np.zeros((T,W)) if action is None else action
    ll={k:np.zeros((T,n)) for k,n in SHAPES.items()}
    ll["input"][:]=.5+a
    ll["source"][:]=-2
    ll["mesh"][0,:3]=[1,2,3]
    ll["source"][0,:3]=[1,-1,-2]
    h="a"*64
    return Trace(HOLD[0],h,h,s.witness,h,h,tuple(range(1,T+1)),a,tuple(ll.items()))

def sample_gate_record(s,seed,root,pair=True):
    r={"witness":s.witness,"seed":seed,"root":root,"pair_gate":pair}
    r["receipt"]=pin(r);return r

class FiberTests(unittest.TestCase):
    def test_exact_signed_inverse(self):
        C=np.stack([-np.eye(D),np.eye(D)],axis=-1).reshape(D,2*D)
        u=np.array([.05,-.10,.07,-.04])
        goal=predict(C,u)
        found=fit_inverse(C,goal)
        np.testing.assert_allclose(found,u,atol=2e-8)
    def test_l1_bound(self):
        C=np.stack([-np.eye(D),np.eye(D)],axis=-1).reshape(D,2*D)
        u=fit_inverse(C,np.ones(D)*20)
        self.assertAlmostEqual(np.abs(u).sum(),BUDGET,10)
    def test_zero_rank(self):
        self.assertEqual(sv_rank(np.zeros((12,8)))[0],0)
        self.assertAlmostEqual(project_residual(np.zeros((12,8)),np.ones(12)),1.)
    def test_null_reference(self):
        self.assertFalse(plan({},np.zeros(12),"local")["permit"])
    def test_local_phase_selection(self):
        C=np.stack([-np.eye(D),np.eye(D)],axis=-1).reshape(D,2*D)
        charts={1:{"C":C,"validated":True},2:{"C":C*0,"validated":False},3:{"C":C*0,"validated":False}}
        t=np.array([.5,.1,-.3,0])
        self.assertEqual(plan(charts,t,"local")["phase"],1)
        self.assertTrue(plan(charts,t,"local")["permit"])
        self.assertFalse(plan(charts,t,"fixed3")["permit"])
    def test_unvalidated_projection_is_not_permission(self):
        C=np.ones((4,8));charts={p:{"C":C,"validated":False} for p in PHASES}
        self.assertFalse(plan(charts,np.ones(4)*.5,"local")["permit"])
    def test_source_categories(self):
        m=trace().grounded().reshape(T,Z,N)
        self.assertEqual(m[0,1,0],1)
        self.assertEqual(np.sum(m),1)
    def test_source_identity(self):
        r=source().record();r["role_ids"]=[4,3]
        with self.assertRaises(ValueError):Source.decode(r)
    def test_trace_tamper(self):
        r=trace().record();r["layers"]["source"][0][0]=2
        with self.assertRaises(ValueError):Trace.decode(r)
    def test_trace_prefix(self):
        z=trace();a=axis_action(2,0,1);r=trace(a).record()
        r["layers"]["pre_soma"][0][0]=.1;t=Trace.decode(r)
        with self.assertRaises(ValueError):match(z,t,a)
    def test_wrong_owner(self):
        z=trace();r=z.record();r["owner"]=HOLD[1];t=Trace.decode(r)
        with self.assertRaises(ValueError):match(z,t,z.action)
    def test_readonly_trace_arrays(self):
        with self.assertRaises(ValueError):trace().layer("mesh")[0,0]=99
    def test_same_phase_equal_dose(self):
        a={"phase":1,"u":[.1,.1,0,0]};b={"phase":2,"u":[0,0,.2,0]}
        s=swap_action(a,b);self.assertAlmostEqual(np.sum(s*s),.02)
        self.assertEqual(np.flatnonzero(np.any(s,axis=1)).tolist(),[0])
    def test_swap_abstains_outside_bound(self):
        a={"phase":1,"u":[.36,0,0,0]};b={"phase":2,"u":[.09,.09,.09,.09]}
        self.assertIsNone(swap_action(a,b))
    def test_gate_requires_role_separation(self):
        p={"permit":True};o={"relative":.2,"grounded_effect":.1,"cost":.01,"protected":.05,"atp_deficit":.01}
        w={"relative":.25,"cost":.01}
        self.assertFalse(role_gate(p,o,w,.1,True))
        self.assertTrue(role_gate(p,o,{"relative":.6,"cost":.01},.1,True))
        self.assertFalse(role_gate(p,o,{"relative":.6,"cost":.01},.1,False))
    def test_ledger_independent_held(self):
        s=source();l=ShadowLedger();rr=[sample_gate_record(s,DEV[0],"b"*64),sample_gate_record(s,HOLD[0],"c"*64)]
        self.assertFalse(l.admit(s,rr));self.assertIsNone(l.lookup(s.witness))
    def test_ledger_transaction_and_revoke(self):
        s=source();l=ShadowLedger();rr=[sample_gate_record(s,HOLD[0],"b"*64),sample_gate_record(s,HOLD[1],"c"*64)]
        old=l.digest()
        with self.assertRaises(RuntimeError):l.admit(s,rr,fault=True)
        self.assertEqual(old,l.digest());self.assertTrue(l.admit(s,rr))
        self.assertFalse(l.lookup(s.witness)["runtime_authority"])
        l.revoke(s.witness);self.assertIsNone(l.lookup(s.witness))
        with self.assertRaises(ValueError):l.admit(s,rr)
    def test_ledger_tampered_receipt(self):
        s=source();l=ShadowLedger();r=sample_gate_record(s,HOLD[0],"b"*64)
        r["pair_gate"]=False
        with self.assertRaises(ValueError):l.admit(s,[r])
if __name__=="__main__":unittest.main()
