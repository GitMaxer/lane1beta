"""Pure Wave58 schedule/credit contracts, not simulated recall results."""
import unittest
from ziwago.organism.transition_credit import TransitionPlan
from ziwago.organism.episodic_competition import EpisodicCompetitionCredit
from ziwago.scco.episodic_replay import EpisodicSpecificity
from ziwago.scco.closure_specificity import pin_closure
from ziwago.scco.fresh_replay import pin_fresh,cohort_order,FreshReplay
from tools.probes.episodic_competition import annotate_competition,opportunity_summary
from test_wave57_sequence_closure import receipt,contrast,entry


class Wave58Contracts(unittest.TestCase):
    def setUp(self):
        self.plan=TransitionPlan({"a":[10,2,1],"b":[10,3,1],"c":[11,4,1]},31)

    def test_only_actual_wrong_competing_interior_update(self):
        for mode,expected in (("closure_balance",0.),("closure_contrast",0.),("episodic_competition",.25)):
            c=EpisodicCompetitionCredit(self.plan,mode)
            row=c.control("a",[10],2,1,31,2.,3,-.05)
            self.assertEqual(row["competing_winner"],3)
            self.assertEqual(row["requested_fraction"],expected)
            self.assertEqual(row["applied_gain"],2.)
            result=c.consume(row,receipt(2,1,[10],3),contrast(3,expected) if expected else {})
            self.assertEqual(result["competition_extra"],expected>0)

    def test_noncompetitor_and_eventless_preserve_wave57(self):
        for prefix,target,pos,pred,margin in (([10],2,1,31,-.1),([10],2,1,2,.05),
                ([10],2,1,None,None),([10,2],1,2,31,-.2),([],10,0,11,-.2)):
            c=EpisodicCompetitionCredit(self.plan,"episodic_competition")
            row=c.control("a",prefix,target,pos,31,2.,pred,margin)
            self.assertFalse(row["competition_extra"])
            self.assertEqual(row["wave57_requested_fraction"],row["requested_fraction"])
            c.consume(row,receipt(target,pos,prefix,pred,loss=2. if pred is not None else None),
                      contrast(pred,row["requested_fraction"]) if row["requested_fraction"] else {})

    def fixture(self):
        q=[{"priority":100},entry("a1","a",1,2,"distinct_transition","interior",1,-.1,10),
           entry("b1","b",1,3,"distinct_transition","interior",1,-.1,9),
           entry("a2","a",2,1,"shared_transition","surface_end",1,.3,80),
           entry("b2","b",2,1,"shared_transition","surface_end",31,-.1,4),
           entry("a3","a",3,31,"eos","eos",1,-.1,2),
           entry("a4","a",1,2,"distinct_transition","interior",1,-.15,11)]
        f=pin_fresh(q,first_tick=20,final_tick=30,namespace="wave57")
        receipts={r["learning_receipt"]["wave57_presentation_id"]:r["learning_receipt"] for r in q[1:]}
        return q,f,pin_closure(q,f,receipts)

    def test_event_diversity_is_before_lane_debt(self):
        q,f,p=self.fixture()
        scope=EpisodicSpecificity(p)
        order,cohorts,_=cohort_order(q,f,{},"fresh_balanced","wave57")
        self.assertEqual(scope.episodic_order(q,order,cohorts)[0],6)
        scope.observe(scope.row(q[6]),False)
        self.assertEqual(scope.episodic_order(q,order,cohorts)[0],6)
        scope.observe(scope.row(q[6]),True)
        self.assertEqual(scope.episodic_order(q,order,cohorts)[0],2)
        scope.observe(scope.row(q[2]),True)
        self.assertEqual(scope.summary()["distinct_by_event"],{"a":1,"b":1})
        self.assertNotIn(scope.episodic_order(q,order,cohorts)[0],(1,2,6))
        order,cohorts,_=cohort_order(q,f,{"fresh":2},"fresh_balanced","wave57")
        self.assertEqual(scope.episodic_order(q,order,cohorts)[0],0)

    def test_reserve_requires_another_physically_eligible_unserved_episode(self):
        q,f,p=self.fixture()
        scope=EpisodicSpecificity(p)
        a,b=scope.row(q[1]),scope.row(q[2])
        self.assertEqual(scope.reserve("fresh",a,{"a","b"}),.25)
        self.assertEqual(scope.reserve("fresh",a,{"a","b","c"}),.5)
        self.assertEqual(scope.reserve("fresh",a,{"a"}),0.)
        self.assertEqual(scope.reserve("carried",a,{"b"}),0.)
        self.assertEqual(scope.reserve("fresh",scope.row(q[3]),{"b"}),0.)
        scope.observe(b,True)
        self.assertEqual(scope.reserve("fresh",a,{"b"}),0.)
        with self.assertRaises(ValueError):
            FreshReplay(None,"fresh_persistent",f,"wave57",p)
        self.assertTrue(FreshReplay(None,"fresh_persistent",f,"wave57",p,wave58=True).wave58)

    def test_posthoc_competition_and_opportunity_statuses(self):
        for surface,eos,status in (([10,3,1],True,"competing_event_token"),([10],True,"premature_eos"),
                ([10,1,1],True,"shared_token"),([10,2,1],True,"correct")):
            panel={"train/a":{"split":"train","surface_ids":surface,
                               "wave57_closure":{"available":True,"committed_eos":eos}}}
            result=annotate_competition(panel,self.plan)["train/a"]["wave58_interior"]["positions"][0]
            self.assertEqual(result["status"],status)
            self.assertTrue(result["prefix_correct"])
        rows=[{"status":"positive","cohort":"fresh","event_id":"a","lane":"distinct","predicted_l1":.1},
              {"status":"no_tag","cohort":"carried","event_id":None,"lane":None,"predicted_l1":0}]
        self.assertEqual(opportunity_summary(rows)["positive_fresh_distinct_events"],["a"])
