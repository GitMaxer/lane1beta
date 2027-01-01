from dataclasses import replace
from fractions import Fraction as F
import pytest
if __package__:
 from .opportunity_credit import Slot,Window,Schedule,Attempt,assess,panel
else:
 from opportunity_credit import Slot,Window,Schedule,Attempt,assess,panel

MASK=(False,True,False,False,True,False,False,True)

def slots(g=(F(0),F(0)),mask=MASK):
 return tuple(Slot(i,(0,1),(4,5) if v else (0,0),3 if v else 0,g if i<3 else (F(0),F(0)),.9,.1) for i,v in enumerate(mask))

def fixture(source='s',phase='new',quality=(1,0,0)):
 anchor=Window('anchor','neutral',1,'state','rng','__neutral__','ctx','neutral',False,'seam','stim',0,(1.,1.),(0.,0.),'neutral',slots())
 s=Schedule.from_anchor(anchor,(0,1,2),minimum=3)
 arms=[]
 for arm,g,q in zip(('adaptive','chemical_frozen','sham'),((F(3,4),F(1,4)),(F(1,4),F(3,4)),(F(1,2),F(1,2))),quality):
  arms.append(Window(arm,source+'-'+arm,1,'state','rng',source,'ctx','h',True,'seam','stim',0,(1.,1.),(0.,0.),arm,slots(g),q,'quality-'+arm,bool(q),True,9))
 return Attempt(source,phase,anchor,s,*arms,1 if phase=='old' else 0,'prior')


def test_event_aligned_not_every_slot_and_all_attempt_gate():
 a=fixture('old','old',(1,1,1));b=fixture('new','new');r=panel([a,b],[('old','old'),('new','new')])
 assert r['legacy_strict']==0 and r['opportunity_eligible']==2 and r['credit_eligible']==2 and r['panel_gate']
 assert r['old_preserved'] and r['new_gain_both'] and r['paired_quality_bounds_frozen']==(.5,.5)
 assert r['gain_credit_proposal']=={'old':(F(0),F(0)),'new':(F(3,8),F(-3,8))}
 for row in r['rows']:
  assert row.mandatory==8 and row.anchor_opportunities==3 and row.anchor_nonopportunity==5 and row.observed==(8,8,8) and row.eventful==(3,3,3)

@pytest.mark.parametrize('bad,reason',[
 ('missing_slot','missing_mandatory_slot_or_arm'),('missing_arm','missing_mandatory_slot_or_arm'),('missing_anchor','missing_anchor_attempt'),('zero','missing_response_in_anchor_opportunity'),('unmatched_dose','unmatched_slot_dose'),('route','active_route_mismatch'),('support','state_route_or_full_support_mismatch'),('state','state_route_or_full_support_mismatch'),('chem','state_route_or_full_support_mismatch'),('stim','state_route_or_full_support_mismatch'),('no_quality','no_native_quality_outcome'),('empty_eos','empty_or_incomplete_adaptive_response'),('budget','generation_budget_mismatch'),('same_owner','nonindependent_owner_or_controller_plan'),('same_plan','nonindependent_owner_or_controller_plan'),('same_gain','no_realized_zone_gain_contrast')])
def test_negative_cases(bad,reason):
 a=fixture();x=a.adaptive
 if bad=='missing_slot':a=replace(a,adaptive=replace(x,slots=(None,)+x.slots[1:]))
 elif bad=='missing_arm':a=replace(a,sham=None)
 elif bad=='missing_anchor':a=replace(a,anchor=None)
 elif bad=='zero':a=replace(a,adaptive=replace(x,slots=slots((F(3,4),F(1,4)),(False,)*8)))
 elif bad=='unmatched_dose':a=replace(a,adaptive=replace(x,slots=(replace(x.slots[0],dose=(F(1),F(1))),)+x.slots[1:]))
 elif bad=='route':a=replace(a,adaptive=replace(x,slots=(replace(x.slots[0],active=(0,),dose=(F(1),F(0))),)+x.slots[1:]))
 elif bad=='support':a=replace(a,adaptive=replace(x,factual_support=False))
 elif bad=='state':a=replace(a,adaptive=replace(x,state='foreign'))
 elif bad=='chem':a=replace(a,adaptive=replace(x,initial_atp=(.8,.9)))
 elif bad=='stim':a=replace(a,adaptive=replace(x,stimulus='wrong'))
 elif bad=='no_quality':a=replace(a,adaptive=replace(x,quality=None,quality_pin=None,nonempty=None,eos=None,quality_ticks=None))
 elif bad=='empty_eos':a=replace(a,adaptive=replace(x,quality=0,nonempty=False))
 elif bad=='budget':a=replace(a,adaptive=replace(x,quality_ticks=8))
 elif bad=='same_owner':a=replace(a,adaptive=replace(x,owner=a.sham.owner))
 elif bad=='same_plan':a=replace(a,adaptive=replace(x,plan_pin=a.sham.plan_pin))
 elif bad=='same_gain':a=replace(a,adaptive=replace(x,slots=a.sham.slots))
 r=assess(a);assert not r.credit_eligible and r.reason==reason


def test_anchor_no_opportunity_cannot_use_treatment_opened_slots():
 a=fixture();anchor=replace(a.anchor,slots=slots(mask=(False,)*8));s=Schedule.from_anchor(anchor,(0,1,2));a=replace(a,anchor=anchor,schedule=s)
 assert assess(a).reason=='no_preregistered_anchor_opportunity'


def test_missing_bounds_and_old_loss_cannot_hide():
 a=fixture('old','old',(0,1,1));b=fixture('new','new');r=panel([a,b],[('old','old'),('new','new')]);assert not r['panel_gate'] and not r['old_preserved']
 a=fixture('old','old',(1,1,1)); b=replace(b,adaptive=None);r=panel([a,b],[('old','old'),('new','new')]);assert r['paired_quality_bounds_sham']==(0.,.5) and r['attempts']==2 and not r['panel_gate']
 with pytest.raises(ValueError):panel([a],[('old','old'),('new','new')])


def test_frozen_chemistry_control_required_even_if_sham_improves():
 a=fixture('old','old',(1,1,1));b=fixture('new','new',(1,1,0));r=panel([a,b],[('old','old'),('new','new')]);assert not r['new_gain_both'] and not r['panel_gate']


def test_treating_quiet_as_missing_blocks_not_imputes():
 a=fixture();r=assess(a);assert r.opportunity_pass and not r.original_strict
 x=a.adaptive;a=replace(a,adaptive=replace(x,slots=(None,)+x.slots[1:]));r=assess(a);assert r.observed==(7,8,8) and not r.opportunity_pass


def test_unverified_prior_cannot_claim_old_retention_or_new_acquisition():
 a=fixture('old','old',(1,1,1));b=fixture('new','new');b=replace(b,prior_quality=None,prior_pin=None)
 r=panel([a,b],[('old','old'),('new','new')]);assert r['new_gain_both'] and not r['new_baseline_confirmed'] and not r['panel_gate'] and not r['gain_credit_proposal']


def test_tolerance_is_diagnostic_not_causal_credit():
 a=fixture();x=a.adaptive;s=replace(a.schedule,dose_tol=F(1,100))
 x=replace(x,slots=(replace(x.slots[0],dose=(F(3,4)+F(1,1000),F(1,4))),)+x.slots[1:]);r=assess(replace(a,schedule=s,adaptive=x))
 assert r.opportunity_pass and not r.credit_eligible and r.reason=='tolerated_nonexact_dose_diagnostic_only'
