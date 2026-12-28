"""Wave57 pure policy contracts, not simulated native recall."""
import unittest
from ziwago.organism.transition_credit import TransitionPlan
from ziwago.organism.closure_credit import ClosureCredit
from ziwago.scco.closure_specificity import pin_closure,ClosureSpecificity
from ziwago.scco.fresh_replay import pin_fresh,cohort_order
from tools.probes.sequence_closure import closure_evidence


def receipt(target,pos,prefix,pred,loss=2.):
    return {"target_token_id":target,"target_position":pos,"prefix_ids":list(prefix),
            "predicted_before_update":pred,"loss_status":"scored" if loss is not None else "eventless",
            "mesh_event_available":loss is not None,"loss":loss}


def contrast(foil,fraction=.25):
    return {"wave52_contrastive_credit":{"status":"applied","requested_fraction":fraction,
            "applied_fraction":fraction,"foil_token_id":foil,"target_credit_before":.9,
            "target_credit_after":.9,"negative_mass_before":.9,"negative_mass_after":.90000001,
            "foil_credit_before":-.2,"foil_credit_after":-.4}}


def entry(pid,event,pos,target,kind,boundary,pred,margin,priority):
    r={**receipt(target,pos,[10]*pos,pred),"event_id":event,"window_offset":0,"event_position":pos,
       "wave57_presentation_id":"wave57/"+pid,"wave57_admitted_tick":21,
       "wave57_transition_kind":kind,"wave57_boundary":boundary,"wave57_competition_margin":margin}
    return {"priority":priority,"learning_receipt":r}


class Wave57Contracts(unittest.TestCase):
    def setUp(self):
        self.plan=TransitionPlan({"a":[10,2,1],"b":[11,3,1]},31)

    def test_strong_eventless_and_interior_unchanged(self):
        c=ClosureCredit(self.plan,"closure_contrast")
        args=[([],10,0,10,.4),([10],2,1,1,-.2),([10,2],1,2,1,.4),
              ([10,2,1],31,3,None,None)]
        for prefix,t,p,pred,margin in args:
            row=c.control("a",prefix,t,p,31,2.,pred,margin)
            self.assertEqual(row["wave56_gain_factor"],row["gain_factor"])
            self.assertEqual(row["wave56_requested_fraction"],row["requested_fraction"])
            native=contrast(pred,.5) if row["requested_fraction"] else {}
            c.consume(row,receipt(t,p,prefix,pred,loss=None if pred is None else 2.),native)

    def test_weak_shared_surface_recovers_only_native_gain(self):
        c=ClosureCredit(self.plan,"closure_balance")
        for epoch in range(2):
            for prefix,t,p,pred,margin in (([],10,0,1,-.5),([10],2,1,1,-.4),
                        ([10,2],1,2,1,.02),([10,2,1],31,3,31,.03)):
                row=c.control("a",prefix,t,p,31,1.8,pred,margin)
                if epoch==1 and p==2:
                    self.assertGreater(row["gain_factor"],row["wave56_gain_factor"])
                    self.assertGreater(row["prior_boundary_scored"],0)
                    self.assertEqual(row["closure_reason"],"weak_surface_end")
                self.assertLessEqual(row["applied_gain"],1.8)
                c.consume(row,receipt(t,p,prefix,pred),contrast(pred,.5) if row["requested_fraction"] else {})

    def test_boundary_contrast_is_separate_and_conserved(self):
        c=ClosureCredit(self.plan,"closure_contrast")
        for prefix,t,p,pred,foil in (([10,2],1,2,31,"premature_eos"),
                                     ([10,2,1],31,3,1,"repeated_terminal_surface")):
            row=c.control("a",prefix,t,p,31,2.,pred,-.1)
            self.assertEqual(row["requested_fraction"],.25)
            self.assertEqual(row["boundary_foil"],foil)
            with self.assertRaises(ValueError):
                c.consume(row,receipt(t,p,prefix,pred),contrast(99))
            r=c.consume(row,receipt(t,p,prefix,pred),contrast(pred))
            self.assertEqual(r["native_contrast"]["applied_fraction"],.25)

    def test_invalid_margins_and_wave56_observer(self):
        c=ClosureCredit(self.plan,"wave56")
        for pred,margin in ((1,.1),(10,-.1),(None,0),(1,float("nan"))):
            with self.assertRaises(ValueError):
                c.control("a",[],10,0,31,1.,pred,margin)
        row=c.control("a",[10,2],1,2,31,2.,31,-.3)
        self.assertEqual(row["boundary"],"surface_end")
        self.assertEqual(row["gain_factor"],row["wave56_gain_factor"])
        self.assertEqual(row["requested_fraction"],0.)
        c.consume(row,receipt(1,2,[10,2],31),{})

    def test_address_coverage_and_lane_debt_preserve_carried(self):
        q=[{"priority":100},entry("a1","a",1,2,"distinct_transition","interior",1,-.1,10),
           entry("b1","b",1,3,"distinct_transition","interior",1,-.1,9),
           entry("a2","a",2,1,"shared_transition","surface_end",1,.3,80),
           entry("b2","b",2,1,"shared_transition","surface_end",31,-.1,4),
           entry("a3","a",3,31,"eos","eos",1,-.1,2),
           entry("a0","a",0,10,"onset","interior",1,-.2,90)]
        f=pin_fresh(q,first_tick=20,final_tick=30,namespace="wave57")
        receipts={r["learning_receipt"]["wave57_presentation_id"]:r["learning_receipt"] for r in q[1:]}
        scope=ClosureSpecificity(pin_closure(q,f,receipts))
        order,cohorts,_=cohort_order(q,f,{},"fresh_balanced","wave57")
        self.assertEqual(scope.closure_order(q,order,cohorts)[0],1)
        scope.observe(scope.row(q[1]),False)
        self.assertEqual(scope.closure_order(q,order,cohorts)[0],1)
        scope.observe(scope.row(q[1]),True)
        self.assertEqual(scope.closure_order(q,order,cohorts)[0],4)
        scope.observe(scope.row(q[4]),True)
        self.assertEqual(scope.closure_order(q,order,cohorts)[0],5)
        scope.observe(scope.row(q[5]),True)
        self.assertEqual(scope.closure_order(q,order,cohorts)[0],6)
        order,cohorts,_=cohort_order(q,f,{"fresh":3},"fresh_balanced","wave57")
        self.assertEqual(scope.closure_order(q,order,cohorts)[0],0)
        self.assertEqual(scope.summary()["positive_by_lane"],{"distinct":1,"surface_end":1,"eos":1})
        q[4]["learning_receipt"]["wave57_competition_margin"]=-.3
        with self.assertRaises(ValueError):
            scope.row(q[4])

    def test_distinguish_missing_suffix_eos_and_interior(self):
        for ids,eos,expected in (([10,2,1],True,"exact_closure"),
                ([10,2,1],False,"missing_eos"),([10,2],True,"missing_surface_end"),
                ([10,2],False,"unfinished_surface"),([10,2,9],True,"wrong_surface_end"),
                ([10,9,1],True,"interior_miss"),([10,2,1,1],True,"surface_overrun")):
            r={"expected_ids":[[10,2,1]],"surface_ids":ids,"decoder_ids":ids+([31] if eos else []),
               "diagnostic":{"main_beam_entered":True,"generation_route":"beam_decoder","committed_native_eos":eos}}
            self.assertEqual(closure_evidence(r)["status"],expected)
