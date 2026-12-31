"""Mechanical positive/negative controls. Never evidence of native efficacy."""
import argparse
import copy
import json
from pathlib import Path
import unittest
from dataclasses import replace
import numpy as np
from reachability import *


class Plant:
    def __init__(self,seed,*,dead=False,harm=False,replay=False):
        self.seed=seed;self.dead=dead;self.harm=harm
        self.anchor=pin(["fixture",seed])
        rng=np.random.default_rng(42 if replay else seed)
        self.base=rng.uniform(.35,.55,(T,8));self.base[-1]=[.75,0,0,0,0,0,0,0]
        self.mesh=rng.uniform(.15,.35,(T,32))

    def run(self,s):
        d=frozen(s,(T,8));x=self.base+d;mesh=self.mesh.copy()
        p=d[:,:DIM]@DIRECTIONS[0]
        # Single-component causal threshold and post-pulse persistence.
        q=np.cumsum(np.where(np.abs(p)>=.1,p,0.))
        if not self.dead:mesh[:-1,:8]+=q[:-1,None]
        if self.harm:mesh[-1,:8]+=10*np.abs(q[-1])
        vals={k:np.zeros((T,n)) for k,n in SHAPES.items()}
        vals.update(router=x,gates=np.tile([.5,.5],(T,1)),afferents=np.tile(x,(1,2)),mesh=mesh,
                    somatic=np.tile(p[:,None],(1,64))-65,energy=np.ones((T,64))*.8)
        return Trace(self.seed,self.anchor,self.anchor,pin([self.anchor,d.tolist(),mesh.tolist()]),tuple(range(3,T+3)),d,
                     tuple((k,vals[k]) for k in SHAPES))


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.good=experiment(Plant,"synthetic threshold positive control")

    def test_program_inventory_and_cost(self):
        self.assertEqual(len(PROGRAMS),48);self.assertEqual(len(BY_KEY),48)
        self.assertTrue(np.allclose(DIRECTIONS@DIRECTIONS.T,np.eye(4)))
        for p in PROGRAMS:
            self.assertAlmostEqual(np.sum(p.schedule()**2),p.cost)
            self.assertTrue(np.array_equal(p.opposite().schedule(),-p.schedule()))
            self.assertTrue(np.all(p.schedule()[-1]==0))

    def test_positive_frozen_reachability(self):
        r=self.good
        self.assertTrue(r["component_qualification"]);self.assertFalse(r["runtime_promotion"])
        self.assertTrue(r["independent"]);self.assertTrue(all(r["policy"]["programs"].values()))
        self.assertNotEqual(r["policy"]["programs"]["A"],r["policy"]["programs"]["B"])

    def test_threshold_dead_zone(self):
        r=experiment(lambda s:Plant(s,dead=True),"synthetic dead zone")
        self.assertFalse(r["component_qualification"]);self.assertTrue(r["independent"])
        self.assertTrue(all(v is None for v in r["policy"]["programs"].values()))
        self.assertTrue(all(x["minimum_observed_cost"]["mesh"] is None for x in r["layer_atlas"].values()))
        self.assertTrue(all(x["minimum_observed_cost"]["router"] is not None for x in r["layer_atlas"].values()))

    def test_protected_harm(self):
        r=experiment(lambda s:Plant(s,harm=True),"synthetic protected harm")
        self.assertFalse(r["component_qualification"])

    def test_cal_cannot_rescue_or_tune(self):
        r=experiment(lambda s:Plant(s,harm=s in CAL),"negative calibration")
        self.assertEqual(r["policy"],self.good["policy"])
        self.assertFalse(r["calibration"]["accepted"]);self.assertTrue(r["held"]["accepted"])
        self.assertFalse(r["component_qualification"])

    def test_physical_replay_refusal(self):
        r=experiment(lambda s:Plant(s,replay=True),"replayed plant")
        self.assertFalse(r["independent"]);self.assertFalse(r["component_qualification"])

    def test_tape_recompute(self):
        q=verify_report(json.loads(json.dumps(self.good)))
        self.assertEqual(q["policy"],self.good["policy"])
        self.assertTrue(q["component_qualification"])

    def test_tape_tamper_and_rehashed_score(self):
        r=copy.deepcopy(self.good);r["raw"][str(FIT[0])]["off"]["layers"]["mesh"][0][0]+=.001
        with self.assertRaises(ValueError):verify_report(r)
        r=copy.deepcopy(self.good);r["held"]["roles"]["A"]["mean_relative"]+=.01
        r["checkpoint"]["evidence_sha256"]=pin({k:v for k,v in r.items() if k!="checkpoint"})
        with self.assertRaises(ValueError):verify_report(r)

    def test_rollback_clock_and_input_receipts(self):
        p=Plant(FIT[0]);z=p.run(off());a=p.run(PROGRAMS[0].schedule())
        with self.assertRaises(ValueError):replace(a,restored=pin("tamper"))
        with self.assertRaises(ValueError):replace(a,ticks=(1,2,3,4,5,7))
        with self.assertRaises(ValueError):match(z,replace(a,owner=999),a.schedule)
        with self.assertRaises(ValueError):match(z,a,off())
        with self.assertRaises(ValueError):repeat(z,replace(z,end=pin("tamper")))

    def test_unknown_task_and_bad_program(self):
        with self.assertRaises(ValueError):selected(self.good["policy"],"unwitnessed")
        with self.assertRaises(ValueError):Program(4,1,.12,1)
        with self.assertRaises(ValueError):Program(0,1,.9,1)
        with self.assertRaises(ValueError):fit_policy({CAL[0]:{}})

    def test_no_mutable_trace(self):
        a=Plant(FIT[0]).run(off())
        with self.assertRaises(ValueError):a.layer("mesh").setflags(write=True)
        with self.assertRaises(ValueError):a.schedule[0,0]=1.

    def test_layer_first_change(self):
        p=Plant(FIT[0]);a=p.run(off());b=p.run(Program(0,1,.30,3).schedule())
        d=layer_delta(a,b);self.assertEqual(d["router"]["first_tick"],1);self.assertEqual(d["mesh"]["first_tick"],1)
        self.assertIsNone(d["source"]["first_tick"])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path);a=p.parse_args()
    if a.out:
        r=experiment(Plant,"synthetic threshold positive control; NOT native")
        a.out.write_text(json.dumps(r,separators=(",",":"),allow_nan=False))
    else:unittest.main(argv=[__file__])
