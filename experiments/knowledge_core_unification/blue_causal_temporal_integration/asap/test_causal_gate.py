import unittest,dataclasses,copy
import numpy as np
from causal_gate import *
from role_audit import verify_record,dose_match

def fixture():
    return next(c for i in range(100) if eligible((c:=make_case(777,i)).o,c.b)[0])

class Gate(unittest.TestCase):
    def setUp(self):
        self.c=fixture();self.o=self.c.o;self.b=self.c.b;self.candidates=eligible(self.o,self.b)[0]
        d=features(self.o,self.candidates[0]).size
        self.model=Model(np.zeros((d,4)),frozenset({1,2}))
        self.risk=Risk(self.model,{(i,j):(0.4,)*4 for i in range(6) for j in (0,1)},frozenset({3,4}))
    def test_exact_slot_match(self):
        s=signature(self.o,self.b,self.o.clock)
        for q in (self.o.repeat,self.o.sham,*(a.schedule for a in self.candidates)):
            self.assertEqual(signature(self.o,self.b,q),s)
    def test_revoked_scope_refuses(self):
        for field in ('source','lease','revision','epoch'):
            o=dataclasses.replace(self.o,**{field:getattr(self.o,field)+1})
            self.assertEqual(eligible(o,self.b)[0],())
    def test_control_unmatched_refuses(self):
        i=self.o.repeat[0];rr=tuple(dataclasses.replace(r,weight=r.weight*.7) if r.address==i else r for r in self.o.routes)
        o=dataclasses.replace(self.o,routes=rr)
        self.assertEqual(eligible(o,self.b)[0],())
    def test_energy_and_budget(self):
        self.assertEqual(eligible(self.o,Resource((.01,.01),4,0.))[0],())
        self.assertEqual(eligible(self.o,Resource((.9,.9),3,0.))[0],())
    def test_no_identical_schedule(self):
        self.assertTrue(all(c.schedule not in (self.o.clock,self.o.repeat,self.o.sham) for c in self.candidates))
    def test_no_proof_no_action(self):
        risk=Risk(self.model,{(i,j):(-.1,)*4 for i in range(6) for j in (0,1)},frozenset({3,4}))
        self.assertEqual(choose(risk,self.o,self.b,protect=999)[1],'no_incremental_benefit_proof')
        risk=Risk(self.model,{},frozenset({3,4}))
        self.assertEqual(choose(risk,self.o,self.b,protect=999)[1],'no_calibration_proof')
    def test_observed_simple_protection(self):
        self.assertEqual(choose(self.risk,self.o,self.b,protect=0.)[1],'protected_confidence')
        self.assertIsNotNone(choose(self.risk,self.o,self.b,protect=999)[0])
    def test_no_evaluator_label_in_policy(self):
        c=dataclasses.replace(self.c,target=((self.c.target[0]+1)%N,(self.c.target[1]+1)%N),hidden_lane=(self.c.hidden_lane+2)%6)
        self.assertEqual(choose(self.risk,self.c.o,self.c.b,protect=999),choose(self.risk,c.o,c.b,protect=999))
    def test_source_disjoint(self):
        with self.assertRaises(ValueError):panel(self.risk,[make_case(1,0)],0.,999)
    def test_individual_simple_loss_not_hidden_by_aggregate(self):
        a=dict(lost_prior_correct_simple=1,total_slots=20,extra_slots=4,full=10,net=10.)
        b=dict(lost_prior_correct_simple=0,total_slots=20,extra_slots=4,full=5,net=5.)
        p=dict(policy=a,single=b,paired_clock=b,paired_repeat=b,paired_sham=b,matched_fixed=b,paired_dose_exact=True)
        self.assertFalse(passed(p))
    def test_paired_dose_all_assigned_and_fixed_budget(self):
        cs=[make_case(777,i) for i in range(40)]
        p=panel(self.risk,cs,0.,999)
        self.assertEqual(sum(p['reasons'].values()),len(cs))
        self.assertTrue(p['paired_dose_exact'])
        self.assertEqual(p['policy']['extra_slots'],p['matched_fixed']['extra_slots'])
    def test_no_action_if_unqualified(self):
        p=panel(self.risk,[self.c],0.,999,enabled=False)
        self.assertEqual(p['policy']['extra_slots'],0)

class Audit(unittest.TestCase):
    def fixture(self):
        addr=dict(record='p',role='object')
        route=dict(address=addr,zone=1,tile=0,geometry='g',weight=.5)
        d=dict(zone=1,record='p',role='object',tile=0,geometry='g',weight=.5,dose=.1,tick=1)
        return dict(routes=[route],source='s',lease='l',revision=1,epoch=0,ca3='c',budget=1,
                    first_deliveries=[d],second_deliveries=[dict(d,tick=2)],first_frames=[dict(tick=1)],
                    second_new_roles=[],fallback=0)
    def test_actual_weight_provenance(self):
        p=self.fixture();self.assertEqual(len(verify_record(p)['unused']),0)
        p['second_deliveries'][0]['weight']=.9
        with self.assertRaises(ValueError):verify_record(p)
    def test_actual_dose_tolerance(self):
        a=self.fixture();b=copy.deepcopy(a)
        self.assertTrue(dose_match(a,b));b['second_deliveries'][0]['dose']=.2
        self.assertFalse(dose_match(a,b))
if __name__=='__main__':unittest.main()
