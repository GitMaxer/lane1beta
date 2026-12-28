"""Wave55 policy contracts; no synthetic organism-performance claim."""
import unittest
from types import SimpleNamespace
from ziwago.organism.position_credit import PositionCreditBalance
from ziwago.scco.fresh_replay import (
    current_fresh_replay, fresh_replay_scope, cohort_order, pin_fresh, energy_release)


def receipt(t,p,loss=2.,prediction=0):
    return {"target_token_id":t,"target_position":p,
            "loss_status":"scored" if loss is not None else "eventless",
            "loss":loss,"mesh_event_available":loss is not None,"predicted_before_update":prediction}


def entry(priority, pid=None, tick=None):
    return {"priority":priority,"learning_receipt":
        {"wave55_presentation_id":pid,"wave55_admitted_tick":tick,"loss_status":"scored"}}


class Wave55Contracts(unittest.TestCase):
    def test_cold_start_and_target_frequency(self):
        c=PositionCreditBalance(enabled=True)
        for t,p,l,pred in [(11,0,3.,0),(3,1,1.,3),(31,3,.1,31)]:
            control=c.control(t,p,31,2.)
            self.assertEqual(control["factor"],1.)
            c.consume(control,receipt(t,p,l,pred))
        onset=c.control(12,0,31,2.)
        self.assertEqual(onset["factor"],1.)
        c.consume(onset,receipt(12,0,3.,0))
        for _ in range(3):
            eos=c.control(31,3,31,2.)
            self.assertGreaterEqual(eos["factor"],.25)
            self.assertLessEqual(eos["factor"],.5)
            c.consume(eos,receipt(31,3,.1,31))
        last=c.control(31,3,31,2.)
        self.assertLess(last["recurrence_factor"],1.)
        self.assertLess(last["applied_gain"],1.)

    def test_baseline_and_unscored(self):
        c=PositionCreditBalance(enabled=False)
        for t,p in [(11,0),(3,1),(31,3),(31,3)]:
            x=c.control(t,p,31,1.7)
            self.assertEqual(x["applied_gain"],1.7)
            c.consume(x,receipt(t,p,None))
        self.assertEqual(sum(c.scored.values()),0)
        self.assertFalse(c.tokens)

    def test_consumption_identity_and_validation(self):
        c=PositionCreditBalance(enabled=True)
        x=c.control(1,0,31,2.)
        for attempt in (lambda:c.control(3,1,31,2.),lambda:c.consume(dict(x),receipt(1,0)),
                        lambda:c.consume(x,receipt(2,0)),lambda:c.consume(x,receipt(1,0,float("nan")))):
            with self.assertRaises(ValueError):
                attempt()
        self.assertEqual(sum(c.scored.values()),0)
        c.consume(x,receipt(1,0))
        with self.assertRaises(ValueError):
            c.consume(x,receipt(1,0))
        with self.assertRaises(ValueError):
            c.control(1,0,31,2.21)

    def test_actual_cohort_order_and_stable_native_priority(self):
        q=[entry(10),entry(1,"wave55/a",21),entry(8),entry(2,"wave55/b",22)]
        f=pin_fresh(q,first_tick=20,final_tick=24)
        self.assertEqual(f,{"wave55/a":21,"wave55/b":22})
        self.assertEqual(cohort_order(q,f,{},"qualified_priority")[0],[0,2,3,1])
        self.assertEqual(cohort_order(q,f,{},"fresh_balanced")[0],[3,1,0,2])
        self.assertEqual(cohort_order(q,f,{"fresh":1},"fresh_balanced")[0],[0,2,3,1])
        self.assertEqual(cohort_order(q,f,{"fresh":1,"carried":1},"fresh_balanced")[0],[3,1,0,2])
        self.assertEqual([r["priority"] for r in q],[10,1,8,2])
        self.assertEqual(cohort_order(q[:1],f,{},"fresh_balanced")[0],[0])

    def test_invalid_cohort_and_tick(self):
        for q in ([entry(1,"wave55/a",20)],[entry(1,"wave55/a",25)],
                  [entry(1,"wave55/a",21),entry(1,"wave55/a",21)],[entry(1,None,21)]):
            with self.assertRaises(ValueError):
                pin_fresh(q,first_tick=20,final_tick=24)
        with self.assertRaises(ValueError):
            cohort_order([entry(1,"wave55/a",21)],{},{},"fresh_balanced")

    def test_zonal_energy_release(self):
        r,allowed=energy_release([.8,.9],[.1,.4],.25)
        self.assertAlmostEqual(r,.9/(1+(.4/.35)**2))
        self.assertTrue(allowed)
        self.assertFalse(energy_release([.5],[.5],.25)[1])
        with self.assertRaises(ValueError):
            energy_release([.6],[float("nan")],.25)

    def test_owner_scope_and_cleanup(self):
        cfg=SimpleNamespace(replay_qualification_enabled=True,replay_audit_enabled=True,
            replay_balanced_enabled=False,replay_resilience_enabled=False,replay_homeostasis_enabled=False)
        core=SimpleNamespace(learning_enabled=True,chemistry=SimpleNamespace(is_awake=True),
            life=SimpleNamespace(learning_enabled=True,training_active=False,cfg=cfg))
        self.assertIsNone(current_fresh_replay(core))
        with self.assertRaisesRegex(RuntimeError,"abort"):
            with fresh_replay_scope(core,"fresh_balanced",{}) as scope:
                self.assertIs(current_fresh_replay(core),scope)
                self.assertIsNone(current_fresh_replay(object()))
                core._evaluation_depth=1
                self.assertIsNone(current_fresh_replay(core))
                core._evaluation_depth=0
                raise RuntimeError("abort")
        self.assertIsNone(current_fresh_replay(core))
