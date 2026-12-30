"""Mechanical controls, NOT evidence of native component efficacy."""
import argparse
import json
from pathlib import Path
import unittest
from dataclasses import replace
import numpy as np
from causal import *
from native_component import REFERENCES

class LinearPlant:
    def __init__(self,seed,*,dead=False,damaging=False,replayed=False):
        self.seed=seed;self.dead=dead;self.damaging=damaging
        self.anchor=pin(["fixture",seed])
        rng=np.random.default_rng(42 if replayed else seed)
        self.base=rng.uniform(.3,.5,(3,8));self.mesh=rng.normal(0,.1,(3,8))
    def run(self,d):
        d=frozen(d,(DIM,));x=self.base.copy();x[0,:DIM]+=d
        m=self.mesh.copy()
        if not self.dead:
            m[0,:DIM]+=2*d;m[1,4:]+=d
        if self.damaging:m[2,:DIM]+=20*d
        return Trace(self.seed,self.anchor,self.anchor,pin([self.anchor,d.tolist(),m.tolist()]),(3,4,5),d,x,m)

class Tests(unittest.TestCase):
    def test_exact_and_near_duplicate_with_distinct_docs(self):
        a=np.arange(12.).reshape(3,4)
        r=replay_audit({"fit":[("a",a)],"cal":[("b",a),("c",a+1e-9)]})
        self.assertFalse(r["independent"]);self.assertEqual(len(r["comparisons"]["fit->cal"]["exact"]),1)
        self.assertEqual(len(r["comparisons"]["fit->cal"]["near"]),1)
    def test_shape_and_signed_zero(self):
        self.assertEqual(fingerprint([[-0.]]),fingerprint([[0.]]))
        self.assertNotEqual(fingerprint([[1.,2.]]),fingerprint([[1.],[2.]]))
        with self.assertRaises(ValueError):fingerprint([float("nan")])
    def test_unique_and_initial_shared_not_full(self):
        a=np.arange(12.).reshape(3,4);b=a.copy();b[1]+=1
        self.assertTrue(replay_audit({"fit":[("a",a)],"cal":[("b",b)]})["independent"])
    def test_true_effect(self):
        r=experiment(LinearPlant,REFERENCES,scope="mechanical")
        self.assertTrue(r["component_consolidation"]);self.assertFalse(r["runtime_promotion"])
        self.assertEqual(r["checkpoint"]["sha256"],pin(r["checkpoint"]["payload"]))
    def test_checkpoint_roundtrip_and_tamper(self):
        r=experiment(LinearPlant,REFERENCES,scope="mechanical")
        cp=r["checkpoint"]
        e={"cal":r["calibration"],"hold":r["held"],"audits":r["physical_replay"],"raw":r["raw"]}
        b=replay_checkpoint(json.loads(json.dumps(cp)),cp["sha256"],e)
        self.assertEqual(pin(b.record()),cp["payload"]["bank_sha256"])
        with self.assertRaises(ValueError):replay_checkpoint(cp,pin("wrong"),e)
        with self.assertRaises(ValueError):replay_checkpoint(cp,cp["sha256"],e|{"raw":{}})
    def test_dead_plant(self):
        r=experiment(lambda s:LinearPlant(s,dead=True),REFERENCES,scope="mechanical")
        self.assertFalse(r["component_consolidation"])
    def test_protected_drift_blocks(self):
        r=experiment(lambda s:LinearPlant(s,damaging=True),REFERENCES,scope="mechanical")
        self.assertFalse(r["component_consolidation"])
    def test_replay_blocks_even_with_effect(self):
        r=experiment(lambda s:LinearPlant(s,replayed=True),REFERENCES,scope="mechanical")
        self.assertTrue(r["calibration"]["accepted"]);self.assertFalse(r["independent"])
        self.assertFalse(r["component_consolidation"])
    def test_hold_cannot_rescue_failed_cal(self):
        r=experiment(lambda s:LinearPlant(s,damaging=s in CAL),REFERENCES,scope="mechanical")
        self.assertTrue(r["held"]["accepted"]);self.assertFalse(r["component_consolidation"])
    def test_rollback_and_foreign_owner(self):
        p=LinearPlant(FIT[0]);a=p.run(np.zeros(DIM));b=p.run(np.ones(DIM)*.1)
        with self.assertRaises(ValueError):replace(b,restored=pin("foreign"))
        with self.assertRaises(ValueError):match(a,replace(b,owner=999),b.delta)
        with self.assertRaises(ValueError):match(a,replace(b,inputs=a.inputs),b.delta)
    def test_repeat_and_dose_guards(self):
        p=LinearPlant(FIT[0]);a=p.run(np.zeros(DIM))
        with self.assertRaises(ValueError):same_repeat(a,replace(a,mesh=a.mesh+.1))
        with self.assertRaises(ValueError):replace(a,delta=np.ones(DIM))
        with self.assertRaises(ValueError):replace(a,ticks=(1,3,4))
    def test_unknown_role_and_fit_leak(self):
        b=Bank((("A",(0.,0.,0.,0.)),("B",(0.,0.,0.,0.))),tuple(pin(s) for s in FIT),0)
        with self.assertRaises(ValueError):b.delta("unwitnessed")
        with self.assertRaises(ValueError):fit_bank({HOLD[0]:{}})
    def test_immutable_observations(self):
        a=LinearPlant(FIT[0]).run(np.zeros(DIM))
        with self.assertRaises(ValueError):a.mesh[0,0]=99.
        with self.assertRaises(ValueError):a.mesh.setflags(write=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path);a=p.parse_args()
    if a.out:
        r=experiment(LinearPlant,REFERENCES,scope="synthetic linear causal positive control; NOT native")
        a.out.write_text(json.dumps(r,indent=2,allow_nan=False))
    else:unittest.main(argv=[__file__])
