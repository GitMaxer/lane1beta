"""Wave56 pure policy contracts, not a surrogate model of recall."""
import unittest
from ziwago.organism.transition_credit import TransitionPlan, TransitionCredit
from ziwago.scco.fresh_replay import cohort_order,pin_fresh
from ziwago.scco.replay_specificity import pin_specificity,ReplaySpecificity
from tools.probes.transition_replay import evaluated_panel


def receipt(target,position,prefix,pred,loss=2.):
    return {"target_token_id":target,"target_position":position,"prefix_ids":list(prefix),
            "predicted_before_update":pred,"loss_status":"scored" if loss is not None else "eventless",
            "mesh_event_available":loss is not None,"loss":loss}


def actual(foil):
    return {"status":"applied","requested_fraction":.5,"applied_fraction":.5,"foil_token_id":foil,
            "target_credit_before":.9,"target_credit_after":.9,"negative_mass_before":.9,
            "negative_mass_after":.9,"foil_credit_before":-.2,"foil_credit_after":-.55}


def entry(pid,event,pos,target,kind,pred,priority,tick=21):
    r = {**receipt(target,pos,[10]*pos,pred),"event_id":event,"window_offset":0,"event_position":pos,
         "wave56_presentation_id":"wave56/"+pid,"wave56_admitted_tick":tick,"wave56_transition_kind":kind}
    return {"priority":priority,"learning_receipt":r}


class Wave56Policy(unittest.TestCase):
    def setUp(self):
        self.plan=TransitionPlan({"a":[10,2,1],"b":[11,3,1],"c":[12,4,1,7]},31)

    def test_pinned_structural_classes_not_token_labels(self):
        for key,prefix,t,p,k in (("a",[],10,0,"onset"),("a",[10],2,1,"distinct_transition"),
            ("b",[11,3],1,2,"shared_transition"),("c",[12,4,1],7,3,"unresolved_transition"),
            ("a",[10,2,1],31,3,"eos")):
            self.assertEqual(self.plan.kind(key,prefix,t,p,31),k)
        self.assertEqual(self.plan.shared_tokens,{1})
        for args in (("a",[11],2,1,31),("a",[10],3,1,31),("unknown",[],2,0,31)):
            with self.assertRaises(ValueError):
                self.plan.kind(*args)

    def test_only_real_wrong_distractor_requests_contrast(self):
        for mode,expected in (("position_aware",0.),("transition_balance",0.),("transition_contrast",.5)):
            c=TransitionCredit(self.plan,mode)
            a=c.control("a",[10],2,1,31,2.,1)
            self.assertEqual(a["requested_fraction"],expected)
            self.assertLessEqual(a["applied_gain"],2.)
            used=c.consume(a,receipt(2,1,[10],1),{"wave52_contrastive_credit":actual(1)} if expected else {})
            self.assertEqual(bool(used["native_contrast"]),bool(expected))
        c=TransitionCredit(self.plan,"transition_contrast")
        for p in (None,2,99):
            a=c.control("a",[10],2,1,31,2.,p)
            self.assertEqual(a["requested_fraction"],0.)
            c.consume(a,receipt(2,1,[10],p,loss=None if p is None else 2.),{})
        for prefix,t,p,pred in (([10,2],1,2,31),([10,2,1],31,3,1)):
            a=c.control("a",prefix,t,p,31,2.,pred)
            self.assertEqual(a["requested_fraction"],0.)
            c.consume(a,receipt(t,p,prefix,pred),{})

    def test_only_prior_scored_correct_shared_is_damped(self):
        c=TransitionCredit(self.plan,"transition_balance")
        for pred,loss,reason in ((None,None,"wave55"),(1,2.,"wave55"),(31,2.,"wave55"),(1,1.,"mastered_shared")):
            a=c.control("a",[10,2],1,2,31,2.,pred)
            self.assertEqual(a["gain_reason"],reason)
            self.assertGreaterEqual(a["gain_factor"],.25)
            c.consume(a,receipt(1,2,[10,2],pred,loss),{})
        x=c.control("b",[11],3,1,31,2.,1)
        self.assertEqual(x["gain_reason"],"missed_distinct")
        self.assertEqual(x["applied_gain"],2.)

    def test_exact_native_conservation_and_single_consumption(self):
        c=TransitionCredit(self.plan,"transition_contrast")
        a=c.control("a",[10],2,1,31,2.,1)
        r=receipt(2,1,[10],1)
        for bad in (None,{**actual(1),"negative_mass_after":.8},actual(99),{**actual(1),"target_credit_after":.8}):
            with self.assertRaises(ValueError):
                c.consume(a,r,{"wave52_contrastive_credit":bad})
        with self.assertRaises(ValueError):
            c.consume(dict(a),r,{"wave52_contrastive_credit":actual(1)})
        c.consume(a,r,{"wave52_contrastive_credit":actual(1)})
        with self.assertRaises(ValueError):
            c.consume(a,r,{"wave52_contrastive_credit":actual(1)})

    def test_specific_replay_preserves_outer_cohort_and_counts_only_actual_positive(self):
        q=[{"priority":100},entry("a1","a",1,2,"distinct_transition",1,4),
           entry("a2","a",1,2,"distinct_transition",31,3),
           entry("b1","b",1,3,"distinct_transition",1,2),
           entry("a0","a",0,10,"onset",1,20),
           entry("b2","b",2,1,"shared_transition",1,10)]
        f=pin_fresh(q,first_tick=20,final_tick=30,namespace="wave56")
        actual_rows={r["learning_receipt"]["wave56_presentation_id"]:r["learning_receipt"] for r in q[1:]}
        s=ReplaySpecificity(pin_specificity(q,f,actual_rows))
        order,cohorts,_=cohort_order(q,f,{},"fresh_balanced","wave56")
        self.assertEqual(order,[4,5,1,2,3,0])
        self.assertEqual(s.order(q,order,cohorts),[1,2,3,4,5,0])
        a=s.row(q[1])
        s.observe(a,False)
        self.assertEqual(s.order(q,order,cohorts)[0],1)
        s.observe(a,True)
        self.assertEqual(s.order(q,order,cohorts),[3,4,5,1,2,0])
        s.observe(s.row(q[3]),True)
        self.assertEqual(s.order(q,order,cohorts)[0],4)
        order,cohorts,_=cohort_order(q,f,{"fresh":2},"fresh_balanced","wave56")
        self.assertEqual(s.order(q,order,cohorts)[0],0)
        self.assertEqual(s.summary()["positive_by_kind"],{"distinct_transition":2})

    def test_pin_rejects_mismatched_address_teacher_or_fresh_clock(self):
        q=[entry("a1","a",1,2,"distinct_transition",1,4)]
        f=pin_fresh(q,first_tick=20,final_tick=30,namespace="wave56")
        pid=next(iter(f))
        with self.assertRaises(ValueError):
            pin_specificity(q,f,{pid:{**q[0]["learning_receipt"],"event_position":2}})
        s=ReplaySpecificity(pin_specificity(q,f,{pid:q[0]["learning_receipt"]}))
        q[0]["learning_receipt"]["target_token_id"]=3
        with self.assertRaises(ValueError):
            s.row(q[0])

    def test_committed_prefix_not_teacher_correctness(self):
        r={"split":"train","expected_ids":[[10,2,1]],"surface_ids":[10,1,2],"decoder_ids":[10,1,2,31],
           "diagnostic":{"main_beam_entered":True,"generation_route":"beam_decoder","committed_native_eos":True}}
        panel=evaluated_panel({"train/a":r},self.plan)
        self.assertEqual(panel["train/a"]["wave56_distinct_transition"]["committed_with_correct_prefix"],0)
        r["surface_ids"]=[10,2,1]
        panel=evaluated_panel({"train/a":r},self.plan)
        self.assertEqual(panel["train/a"]["wave56_distinct_transition"]["committed_with_correct_prefix"],1)
