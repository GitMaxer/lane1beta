"""Pure capacity and fail-closed scoped teacher contracts."""
import unittest
from types import SimpleNamespace
from ziwago.scco.replay_capacity import nominal_slots,capacity_order,settle_debt
from ziwago.scco.fresh_replay import FreshReplay
from ziwago.scco.episodic_replay import PERSISTENT_MODE
from ziwago.organism.episodic_residual import ResidualBank,ARMS
from ziwago.organism.residual_learning import ResidualLearningSession


def row(mass,cohort="carried",lane=None,event=None):
    return {"predicted_l1":mass,"status":"positive" if mass else "no_tag",
            "cohort":cohort,"lane":lane,"event_id":event}


class Wave61Contracts(unittest.TestCase):
    def test_native_clock_includes_current_but_not_earliest_exit(self):
        def slots(elapsed,left=8,interval=1):
            return nominal_slots(elapsed_ms=elapsed,min_ms=3,interval_ms=interval,cycle_ticks_left=left)
        self.assertEqual([slots(e) for e in (0,1,2,3,4)],[3,2,1,1,1])
        self.assertEqual(slots(0,0),1)
        self.assertEqual(slots(0,interval=2),2)
        with self.assertRaises(ValueError): slots(0,interval=0)

    def test_strict_same_cohort_lane_and_unserved_event(self):
        rows=[row(0.),row(.006,"fresh","distinct","a"),row(.030,"fresh","distinct","seen"),
              row(.05),row(.012,"fresh","distinct","b"),row(.04,"fresh","shared","c")]
        order,r=capacity_order(list(range(6)),rows,{}, {"seen":1},remaining=.02,slots=2,mode="strict",debt=0)
        self.assertEqual(order,[0,4,1,2,3,5]); self.assertEqual(r["reason"],"same_class_capacity")
        self.assertEqual(r["same_class_max_l1"],.012)
        order,r=capacity_order([0,1,2,3,4,5],rows,{}, {},remaining=.01,slots=2,mode="strict",debt=0)
        self.assertEqual(order,list(range(6))); self.assertEqual(r["reason"],"native_sufficient")

    def test_borrow_only_last_nominal_slot_with_full_capacity_and_repay(self):
        rows=[row(.005565),row(.0188,"fresh","distinct","a"),row(.004),row(.020,"fresh","shared","b")]
        order=list(range(4)); counts={"fresh":5,"carried":4}
        def choose(mode="borrow",slots=1,debt=0,remaining=.0145,positives=counts):
            return capacity_order(order,rows,positives,{},remaining=remaining,slots=slots,mode=mode,debt=debt)
        ranked,r=choose(); self.assertEqual(ranked,[1,0,2,3]); self.assertTrue(r["borrowed"])
        self.assertEqual(settle_debt(0,r,"fresh",.0145),1)
        self.assertEqual(settle_debt(0,r,"fresh",0.),0)
        for kwargs in ({"mode":"strict"},{"slots":2},{"debt":1},{"remaining":.021},
                       {"positives":{"fresh":7,"carried":4}}):
            ranked,r=choose(**kwargs); self.assertFalse(r["borrowed"]); self.assertEqual(ranked,order)
        _,r=choose(debt=1); self.assertEqual(settle_debt(1,r,"carried",.005565),0)
        self.assertEqual(settle_debt(1,r,"carried",0.),1)
        _,r=capacity_order([0],[row(0.)],{}, {},remaining=.02,slots=1,mode="borrow",debt=0)
        self.assertEqual(r["reason"],"empty"); self.assertIsNone(r["selected_index"])

    def test_policy_requires_persistent_paced_scope(self):
        core=SimpleNamespace()
        for kwargs in ({"capacity_mode":"borrow","mass_cap":.2},
            {"capacity_mode":"unknown","mass_cap":.2,"pace_cycles":6,"pace_cycle_ticks":8},
            {"capacity_mode":"strict","mass_cap":.2,"pace_cycles":6,"pace_cycle_ticks":8,"event_mass_fair":True}):
            with self.assertRaises(ValueError): FreshReplay(core,PERSISTENT_MODE,{},"wave57",{},wave58=True,**kwargs)

    def test_no_residual_teacher_outside_native_scope(self):
        core=SimpleNamespace(learning_enabled=True,life=SimpleNamespace(learning_enabled=True,training_active=True),
                             chemistry=SimpleNamespace(is_awake=True,tick=5),_evaluation_depth=0)
        bank=ResidualBank(core)
        with self.assertRaises(ValueError): ResidualLearningSession(core,bank,ARMS[1])
        bank._sealed=True
        with self.assertRaises(ValueError): ResidualLearningSession(SimpleNamespace(),bank,ARMS[1])
        s=ResidualLearningSession(core,bank,ARMS[1])
        with self.assertRaises(RuntimeError): s.begin(core,[],0,cortical_learning=True,hippocampal_learning=False,
            include_auxiliary_heads=True,ablation={},source_gains=None)
        with self.assertRaises(RuntimeError): s.forward(SimpleNamespace(),[],0,{})
        with self.assertRaises(RuntimeError): s.consume(SimpleNamespace(),[],0,{},None)
        with self.assertRaises(RuntimeError): s.finish(1)


if __name__=="__main__": unittest.main()
