"""Small synthetic mechanics only; deliberately no claim of native evidence."""
import copy
import unittest
import numpy as np
from geometry import *


class Fixture:
    def __init__(self,seed,collapsed=False):
        self.seed=seed; self.collapsed=collapsed

    def run(self,c,p):
        base=np.full((T,WIDTH),.5)
        pre=np.zeros((T,N));energy=np.full((T,N),.99)
        # One group becomes ready at a seed-dependent phase (1..3), other groups
        # have different counts. Observations here are synthetic by design.
        for i in range(4):
            t=(self.seed+i)%3
            pre[:t,group(i)]=1
        d=np.zeros((T,WIDTH)) if p is None else p.schedule(pre,energy)
        layers={k:np.zeros((T,n)) for k,n in SHAPES.items()}
        layers["router"]=base+d
        layers["energy"]=energy.copy();layers["refractory"][:-1]=pre[1:]
        layers["source"][:]=-1;layers["spikes"][:,:7]=1
        mesh=layers["mesh"];mesh[:,16]=self.seed/100000.
        for t in range(WINDOW):
            if np.any(d[t]):
                effect=d[t,:4]
                if self.collapsed:
                    effect=np.array([np.linalg.norm(effect),0,0,0])
                # Fixed duration retained for early stages, finished before protected window.
                mesh[t:T-2,:4]+=effect
        anchor=pin({"seed":self.seed})
        end=pin({"anchor":anchor,"c":c,"schedule":d.tolist()})
        return Trace(self.seed,c,anchor,anchor,end,tuple(range(3,T+3)),d,pre,energy,
                     tuple((k,layers[k]) for k in SHAPES))


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.f=Fixture(FIT[0])
        self.z=self.f.run("c0",None)
        self.a=self.f.run("c0",reference("c0","A"))
        self.b=self.f.run("c0",reference("c0","B"))

    def test_event_causal_groups_and_single_pulse(self):
        r=np.ones((T,N));e=np.full((T,N),.9)
        r[1:,group(0)[:6]]=0;r[2:,group(0)[6:]]=0
        self.assertEqual(np.flatnonzero(np.any(Program("E",0,1,6).schedule(r,e),axis=1)).tolist(),[1])
        self.assertEqual(np.flatnonzero(np.any(Program("E",0,1,10).schedule(r,e),axis=1)).tolist(),[2])
        self.assertEqual(np.count_nonzero(Program("E",1,1,6).schedule(r,e)),0)

    def test_energy_blocks_and_no_future(self):
        r=np.zeros((T,N));e=np.zeros((T,N));e[4:]=1.
        self.assertEqual(np.count_nonzero(Program("E",0,1,6).schedule(r,e)),0)
        e[1:,group(0)]=1.
        d=Program("E",0,1,6).schedule(r,e);self.assertEqual(np.flatnonzero(np.any(d,axis=1)).tolist(),[1])

    def test_equal_budget_reference_and_fixed(self):
        self.assertAlmostEqual(self.a.cost,AMP**2)
        self.assertAlmostEqual(self.f.run("c0",Program("F",3,-1,4)).cost,AMP**2)

    def test_perfect_assignment_and_swap(self):
        r=paired(self.z,self.a,self.b,self.a,self.b)
        self.assertTrue(gate([r]*4));self.assertEqual(r["own"],[0.,0.])
        self.assertGreater(min(r["wrong"]),1.)
        self.assertFalse(gate([paired(self.z,self.b,self.a,self.a,self.b)]*4))

    def test_role_collapse_rejected(self):
        r=paired(self.z,self.a,self.a,self.a,self.b)
        self.assertFalse(gate([r]*4));self.assertEqual(r["separation"],0.)

    def test_zero_ref_and_missed_budget(self):
        self.assertFalse(gate([paired(self.z,self.a,self.b,self.z,self.b)]*4))
        self.assertFalse(gate([paired(self.z,self.z,self.b,self.a,self.b)]*4))

    def test_end_state_rollback_corruption(self):
        r=self.a.record();r["restored"]="0"*64
        with self.assertRaisesRegex(ValueError,"rollback"):Trace.decode(r)

    def test_forged_pre_event(self):
        r=self.a.record();r["pre_refr"][1][0]+=1
        with self.assertRaisesRegex(ValueError,"continuity"):Trace.decode(r)

    def test_wrong_owner_and_context(self):
        for t in (Fixture(FIT[1]).run("c0",reference("c0","A")),
                  self.f.run("c1",reference("c1","A"))):
            with self.assertRaisesRegex(ValueError,"same physical"):
                match(self.z,t,reference("c0","A"))

    def test_schedule_and_router_binding(self):
        with self.assertRaisesRegex(ValueError,"schedule"):
            match(self.z,self.a,reference("c0","B"))
        r=self.a.record();r["layers"]["router"][0][7]+=.01
        with self.assertRaisesRegex(ValueError,"consumed"):
            match(self.z,Trace.decode(r),reference("c0","A"))

    def test_counterfactual_prefix_binding(self):
        p=Program("F",0,1,4);t=self.f.run("c0",p).record()
        t["layers"]["ca"][1][1]=.9
        with self.assertRaisesRegex(ValueError,"prefix"):
            match(self.z,Trace.decode(t),p)

    def test_abstention_end_pin(self):
        r=self.z.record();r["end"]="a"*64
        with self.assertRaisesRegex(ValueError,"OFF-equivalent"):
            match(self.z,Trace.decode(r),None)

    def test_protected_and_energy_fail_closed(self):
        row=paired(self.z,self.a,self.b,self.a,self.b)
        for k in ("protected","energy_deficit"):
            r=copy.deepcopy(row);r[k][0]=.11
            self.assertFalse(gate([r]*4))

    def test_fit_only_guard(self):
        with self.assertRaisesRegex(ValueError,"FIT only"):freeze({s:{} for s in HOLD})

    def test_full_fit_policy_and_context_controls(self):
        # Build parsed FIT rows directly to isolate selection mechanics.
        data={}
        for s in FIT:
            f=Fixture(s)
            data[s]={c:{"off":f.run(c,None),"refs":[f.run(c,reference(c,r)) for r in ROLES],
                         "arms":{p.key:f.run(c,p) for p in PROGRAMS}} for c in CONTEXTS}
        p=freeze(data)
        for c in CONTEXTS:
            a,b=p["contexts"][c]["E"]["joint"]
            self.assertNotEqual(BY_KEY[a].axis,BY_KEY[b].axis)
            self.assertTrue(p["contexts"][c]["E"]["fit_qualified"])
        rr=stage(data,FIT,p)
        self.assertTrue(all(rr[c]["E"]["context_qualified"] for c in CONTEXTS))
        self.assertFalse(p["runtime_authority"])

if __name__=="__main__":unittest.main()
