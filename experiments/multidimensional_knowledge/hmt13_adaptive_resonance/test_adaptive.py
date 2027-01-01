"""Known algebra fixtures, negative controls and true native shared-control parity."""
from dataclasses import replace
import importlib.util
import sys
from pathlib import Path
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from experiments.multidimensional_knowledge.hmt13_adaptive_resonance import core as c
from test_precision_harmonic_morphogenesis import fixture
r,g,h,t,a=c.r,c.g,c.h,c.t,c.a


def synthetic(kind="positive",*,seed=42,mode="adaptive"):
    z,bank=fixture(seed,scale=.03);b=z.boundary(10,token=40);plan=g.propose(z.r,bank,b)
    assert plan.status=="ready";zone=plan.plane.action.zone;other=(zone+1)%8;pop=len(b.frame.final_source)
    conn=c.Connectome(np.broadcast_to(np.arange(pop,dtype=np.int64)[None,:,None],(8,pop,1)),np.ones((8,pop,1),dtype=np.float32))
    events=() if kind=="silent" else (3,) if kind=="single" else (3,6)
    def arm(pulses,sign,f,aligned=False):
        cue=b.initial.cue.astype(np.float32);q=t.scaled_action(z.r,plan.plane.action,f);varied=cue+sign*q.native_delta.astype(np.float32)
        sent=np.stack([varied if k in pulses else cue for k in range(1,c.H+1)])
        fs=[];raw=[];factors=[]
        for k in range(1,c.H+1):
            signed=sign if pulses and k>=pulses[0] else 0
            tags=np.full(pop,-2,dtype=np.int64);vals=np.ones(pop,dtype=np.float32);sp=np.zeros((8,1,pop),dtype=np.float32)
            gate=np.full(8,.5,dtype=np.float32);ne=np.ones(8,dtype=np.float32);pools=np.tile(np.array([1.,0.,0.],dtype=np.float32),(8,1))
            if kind=="chemistry" and k in events:pools[zone,0]=.01
            if k in events:
                tags[:2]=zone;tags[2]=other;sp[zone,0,:2]=1;sp[other,0,2]=1
                strength=(.04 if aligned else .004)*f
                if kind=="phase_null":strength=.004*f
                if kind=="logit_only":strength=0.
                if kind=="spike_switch" and aligned and signed==1:sp[zone,0,1]=0;sp[zone,0,3]=1;tags[1]=-2;tags[3]=zone
                if kind=="metabolic":pools[zone,0]=np.float32(.9+signed*strength);strength=0.
                gate[zone]+=signed*strength;gate[other]+=signed*strength*(4 if kind=="nonlocal" else .1)
                proj=conn.project(sp)
                vals[tags==zone]=gate[zone]*pools[zone,0];vals[tags==other]=gate[other]
            else:proj=conn.project(sp)
            if kind=="recurrent" and k>=3:vals[tags==-2]+=signed*.1*f
            chem=r.ChemicalFrame(b.post.tick+k,"awake",(("ach",4. if kind=="metabolic" else 1.),("ne",4. if kind=="metabolic" else 1.),("p_release",1.)),pools,(),True)
            router=sent[k-1:k].copy();sha=h._digest(sp,gate,tags[None,:],vals[None,:],router,chem.identity)
            counts=np.count_nonzero(sp,axis=(1,2));frame=h.EventFrame(b.post.tick+k,tuple(range(8)),counts,tags,vals,"awake",chem.identity,sha)
            tel=r.TickEvidence(frame.identity,chem,tuple(r.Comparator(j,frame.tick,"observed",(int(counts[j]),0,0,0,0)) for j in range(8)))
            raw.append(g.PhysicalTick(tel,sp,gate,router,tuple(v.dtype.str for v in (sp,gate,router,tags,vals))))
            fs.append(frame);factors.append(c.FactorTick(frame.identity,proj,ne))
        scores=np.full(len(b.vocabulary),-3.);scores[:3]=(.2,.1,-1.)
        response=(.015 if aligned else .001)*f
        if kind=="small_score":response=1e-6*f
        if kind=="reverse":response=-response
        scores[0]+=sign*response
        end=h._digest("controlled-end",[v.identity for v in fs],scores)
        return c.Arm(g.PulseArm(h.Arm("start",end,b.anchor,cue,b.vocabulary,scores,tuple(fs)),sent,tuple(raw)),conn.identity,tuple(factors))
    base=arm((),0,plan.plane.levels[0]);sham=arm((),0,plan.plane.levels[0]);calendar=(c.rendezvous if mode=="adaptive" else c.fixed)(base,zone,plan.threshold)
    phases=[]
    if calendar.status=="ready":
        for idx,pulses in enumerate((calendar.early,calendar.aligned)):
            levels=tuple(c.Signed(f,arm(pulses,1,f,idx==1),arm(pulses,-1,f,idx==1)) for f in plan.plane.levels)
            phases.append(c.Phase(pulses,levels))
    return z,bank,b,plan,c.Observation("synthetic",mode,plan.identity,conn,base,sham,calendar,tuple(phases),c.SHARED_WORK if phases else c.CONTROL_WORK)


class AdaptiveContracts(unittest.TestCase):
    def test_calendar_shared_work_and_factor_credit(self):
        z,bank,b,p,o=synthetic();v=c.assess(z.r,bank,b,p,o,target=10)
        self.assertEqual(o.physical_ticks,112);self.assertEqual(o.schedule.early,(2,5));self.assertEqual(o.schedule.aligned,(3,6))
        self.assertEqual(v.status,"adaptive_phase_hypothesis_only")
        for x in v.contrasts:
            self.assertEqual(x.status,"phase_graded_credit");self.assertGreater(x.aligned_total_local_energy,.99)
            self.assertEqual(x.aligned_factor.status,"factor_reconstructed")
            self.assertAlmostEqual(x.aligned_factor.directional_share[1],1.,places=4)
        self.assertEqual(len(bank.skills),0)

    def test_single_event_refusal_and_chemistry(self):
        for kind,n,status in (("single",1,"ready"),("silent",0,"no_local_delivery"),("chemistry",0,"no_chemistry_admitted_matched_phase")):
            with self.subTest(kind=kind):
                z,bank,b,p,o=synthetic(kind);v=c.assess(z.r,bank,b,p,o,target=10)
                self.assertEqual(o.schedule.status,status);self.assertEqual(len(o.schedule.aligned),n)
                self.assertEqual(v.integrity.physical_ticks,c.SHARED_WORK if n else c.CONTROL_WORK)
                if not n:self.assertEqual(v.status,status);self.assertFalse(v.contrasts)

    def test_physical_not_language_credit_and_total_energy(self):
        for kind,status in (("phase_null","no_amplitude_phase_advantage"),("logit_only","local_amplitude_below_floor"),
                            ("spike_switch","event_topology_changed"),("nonlocal","nonlocal_zonal_amplitude"),
                            ("recurrent","recurrent_or_nonlocal_energy"),("small_score","insufficient_directional_gain"),
                            ("reverse","insufficient_directional_gain")):
            with self.subTest(kind=kind):
                z,bank,b,p,o=synthetic(kind);v=c.assess(z.r,bank,b,p,o,target=10)
                self.assertEqual(v.status,"no_qualified_graded_hypothesis");self.assertEqual(v.contrasts[-1].status,status)
        z,bank,b,p,o=synthetic("metabolic");v=c.assess(z.r,bank,b,p,o,target=10)
        self.assertAlmostEqual(v.contrasts[-1].aligned_factor.directional_share[2],1.,places=4)

    def test_source_and_work_integrity(self):
        z,bank,b,p,o=synthetic()
        for wrong in (replace(o,physical_ticks=192),replace(o,schedule=replace(o.schedule,early=(1,4))),replace(o,phases=o.phases[:1])):
            with self.assertRaises(ValueError):c.assess(z.r,bank,b,p,wrong,target=10)
        x=o.baseline.factors[2].projected.copy();x[0,0]+=.001
        fact=replace(o.baseline.factors[2],projected=x);w=replace(o.baseline,factors=o.baseline.factors[:2]+(fact,)+o.baseline.factors[3:])
        with self.assertRaisesRegex(ValueError,"projection mismatch"):c.assess(z.r,bank,b,p,replace(o,baseline=w,sham=w),target=10)
        x=o.baseline.factors[2].ne_gain.copy();x[p.plane.action.zone]*=1.1
        fact=replace(o.baseline.factors[2],ne_gain=x);w=replace(o.baseline,factors=o.baseline.factors[:2]+(fact,)+o.baseline.factors[3:])
        with self.assertRaisesRegex(ValueError,"amplitude cannot be reconstructed"):c.assess(z.r,bank,b,p,replace(o,baseline=w,sham=w),target=10)
        # Alter scores alone: no change in chosen calendar. Cues/topology and
        # chemistry, not any target-derived output, determine scheduling.
        pulse=replace(o.baseline.pulse,arm=replace(o.baseline.pulse.arm,scores=o.baseline.pulse.arm.scores[::-1]))
        self.assertEqual(c.rendezvous(replace(o.baseline,pulse=pulse),p.plane.action.zone,p.threshold),o.schedule)

    def test_raw_receipt_round_trip(self):
        from experiments.multidimensional_knowledge.hmt13_adaptive_resonance.verify_receipt import observation
        import json
        for kind in ("positive","silent"):
            z,bank,b,p,o=synthetic(kind);e=c.assess(z.r,bank,b,p,o,target=10)
            recovered=observation(json.loads(json.dumps(t._json_data(o))))
            self.assertEqual(recovered.identity,o.identity)
            self.assertEqual(c._evaluate(p,recovered,10,c._validate_physical(b,p,recovered)).evidence_sha,e.evidence_sha)

    def test_portable_does_not_weaken_raw_or_stored_hash(self):
        from experiments.multidimensional_knowledge.hmt13_adaptive_resonance.verify_receipt import _check_evaluation
        z,bank,b,p,o=synthetic();e=c.assess(z.r,bank,b,p,o,target=10)
        stored=t._json_data(e)
        self.assertEqual(_check_evaluation(o,e,stored,10,False),(e.evidence_sha,True))
        stored["contrasts"][0]["aligned_factor"]["relative_residual"]+=1e-15
        with self.assertRaisesRegex(ValueError,"stored evidence digest"):
            _check_evaluation(o,e,stored,10,True)
        def rehash():
            stored["evidence_sha"]=h._digest(o.identity,10,stored["integrity"],stored["contrasts"],stored["coherence"],stored["status"])
        rehash()
        self.assertFalse(_check_evaluation(o,e,stored,10,True)[1])
        with self.assertRaises(ValueError):_check_evaluation(o,e,stored,10,False)
        stored["contrasts"][0]["aligned_factor"]["relative_residual"]+=1e-6
        rehash()
        with self.assertRaisesRegex(ValueError,"derived metric"):
            _check_evaluation(o,e,stored,10,True)

    def test_legacy_recomposition(self):
        z,bank,b,p,o=synthetic(mode="fixed");v=c.assess(z.r,bank,b,p,o,target=10)
        old=c.as_hmt12(o);g._validate(z.r,bank,b,p,old)
        self.assertEqual(g.assess(z.r,bank,b,p,old,target=10).status,"phase_graded_hypothesis")
        self.assertEqual(v.status,"adaptive_phase_hypothesis_only")
        self.assertEqual(o.physical_ticks,c.SHARED_WORK)


@unittest.skipUnless(importlib.util.find_spec("torch"),"actual CPU PyTorch required")
class NativeContracts(unittest.TestCase):
    def test_native_fixed_replay_parity(self):
        from experiments.multidimensional_knowledge.hmt13_adaptive_resonance.audit import native_campaign
        d=native_campaign(full=False,raw=False)
        self.assertTrue(d["legacy_parity"]["exact"])
        self.assertEqual(d["legacy_parity"]["legacy_ticks"],192)
        self.assertEqual(d["legacy_parity"]["shared_ticks"],112)
        self.assertTrue(d["groups"][0]["rollback"])


if __name__=="__main__":unittest.main()
