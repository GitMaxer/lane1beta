import copy,unittest
import numpy as np
from experiments.knowledge_core_unification.yellow.y562.test_epoch import fixture
from experiments.knowledge_core_unification.yellow.y562.epoch import begin
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build
from experiments.knowledge_core_unification.yellow.y485.online import digest,pack
from experiments.knowledge_core_unification.yellow.y604.model import DIM
from experiments.knowledge_core_unification.yellow.y590.frontier import stamp
from .prior import ModelTape,proposal_panel,verify_binding
SAFE=(True,)*4;OWNER=digest('synthetic owner');ROOT=digest('synthetic root')

def tape():return ModelTape(np.zeros(55),np.ones((7,6)),np.zeros(DIM),20)
def pre():return dict(tick=20,phase='awake',atp=[.95]*4,ado=[.05]*4,previous_load=[.1]*4,previous_ca_by_zone=[0.]*4,sha=digest('synthetic resource'))
def cur():return dict(owner_sha=OWNER,root_sha=ROOT,clock=[20,20],resource=pre())
def panel(status='complete_nominal_proposal_panel'):
 return stamp(dict(status=status,tick=21,safe=[True]*4,candidates=[dict(zone=z,current_mass_units=100+z,physical_authority=False) for z in range(4)],physical_authority=False))
def frame(active=(0,1),ev=()):
 sp=np.zeros((4,1,128),'f4');src=np.full((1,128),-1,'i8')
 for z in ev:sp[z,0,z]=1;src[0,z]=z
 return dict(tick=21,active=list(active),spikes=pack(sp),source=pack(src))
def raw(active=(0,1),ev=(),sub=(),root=ROOT):
 sc=dict(owner_sha=OWNER,root_sha=root,tick=21,action_sha=digest(list(sub)));return dict(resource={'scope':sc},receipt=dict(decision={'subset':list(sub)},frame=frame(active,ev),qualified=[z in sub for z in range(4)],deliveries=[None]*4),actual_tonic_units=0)
def shadow(ev=(1,)):
 r=raw(ev=ev);return dict(scope=r['resource']['scope'],raw=r,sha=digest(r),physical_authority=False)
class Tests(unittest.TestCase):
 def test_locked_prediction_pure_and_single_nomination(self):
  t=tape();old=t.pin();r=t.nominate(pre(),panel(),cur(),'event_marginal');self.assertEqual(t.pin(),old);self.assertEqual(r['selected']['zone'],0);self.assertFalse(r['physical_authority']);self.assertTrue(r['actual_commit_required'])
  with self.assertRaises(ValueError):t.nominate(pre(),panel(),cur(),'gibbs_route')
  with self.assertRaises(ValueError):t.clone()
 def test_separate_stock_shadow_only_update_invariant_to_treated_event(self):
  a=tape();b=a.clone();ra=a.nominate(pre(),panel(),cur(),'event_marginal');rb=b.nominate(pre(),panel(),cur(),'event_marginal');sh=shadow(ev=(1,));aa=raw(ev=(0,),sub=(0,));bb=raw(ev=(0,1),sub=(0,));old=a.pin();u=a.advance_after_commit(ra,sh,aa,digest(aa),'committed_source_bound_candidate');v=b.advance_after_commit(rb,sh,bb,digest(bb),'committed_source_bound_candidate');self.assertEqual(a.pin(),b.pin());self.assertNotEqual(a.pin(),old);self.assertNotEqual(u['committed_treated_event'],v['committed_treated_event']);self.assertEqual(u['stock_event'],v['stock_event']);self.assertFalse(u['treated_events_used_for_training']);self.assertFalse(u['physical_authority'])
 def test_uncommitted_or_wrong_root_no_update(self):
  t=tape();old=t.pin();n=t.nominate(pre(),panel(),cur(),'event_marginal');sh=shadow();a=raw(ev=(0,),sub=(0,),root='wrong')
  with self.assertRaises(ValueError):t.advance_after_commit(n,sh,a,digest(a),'committed_source_bound_candidate')
  self.assertEqual(t.pin(),old);a=raw(ev=(1,),sub=(1,))
  with self.assertRaises(ValueError):t.advance_after_commit(n,sh,a,digest(a),'committed_source_bound_candidate')
  self.assertEqual(t.pin(),old)
  with self.assertRaises(ValueError):t.advance_after_commit(n,sh,raw(ev=(0,),sub=(0,)),'wrong','committed_source_bound_candidate')
 def test_unknown_panel_zero_nomination_actual_no_drive_only(self):
  t=tape();n=t.nominate(pre(),panel('bounded_search_unknown_no_nomination'),cur(),'gibbs_route');self.assertIsNone(n['selected']);sh=shadow();bad=raw(ev=(0,),sub=())
  with self.assertRaises(ValueError):t.advance_after_commit(n,sh,bad,digest(bad),'committed_stock_no_drive')
  self.assertIsNotNone(t.pending);r=t.advance_after_commit(n,sh,sh['raw'],sh['sha'],'committed_stock_no_drive');self.assertEqual(r['kind'],'actual_committed_stock_shadow_label');self.assertIsNone(t.pending);self.assertEqual(t.last_tick,21)
 def test_actual_history_contiguous_and_pure(self):
  t=tape();r=t.prime(pre(),frame(ev=(0,)));self.assertEqual(r['tick'],21);self.assertNotEqual(r['model_before_sha'],r['model_after_sha']);self.assertEqual(t.last_tick,21)
  with self.assertRaises(ValueError):t.prime(pre(),frame(ev=(0,)))
 def test_exact_nominal_proposals_before_route_and_deny_inactive(self):
  q,m,tr=fixture(61101);g=choose(q.packet.h()>0,(7,)*4,SAFE,active_cap=2);cc,p=build(q,m,g,tr,budget_multiple=1.);l=begin(q,m,20,p.budget,p.scale);panel0=proposal_panel(q,m,l,tr,SAFE);self.assertEqual(panel0['status'],'complete_nominal_proposal_panel');self.assertEqual(len(panel0['zone_outcomes']),4);self.assertTrue(panel0['candidates']);t=tape();n=t.nominate(pre(),panel0,cur(),'event_marginal');z=n['selected']['zone'];inactive=tuple(k for k in range(4) if k!=z)[:2]
  with self.assertRaises(ValueError):verify_binding(q,m,l,tr,SAFE,inactive,cur(),panel0,n)
  active=(z,inactive[0]);b,pp,s,bound=verify_binding(q,m,l,tr,SAFE,active,cur(),panel0,n);self.assertEqual(b['subset'],(z,));self.assertEqual(b['requested'],tuple(panel0['requested']));self.assertFalse(b['physical_authority']);self.assertEqual(bound['pending_count'],int((q.packet.h()>0).sum()))
  tam=copy.deepcopy(n);tam['selected']['current_mass_units']+=1;tam=stamp({k:v for k,v in tam.items() if k!='sha'})
  with self.assertRaises(ValueError):verify_binding(q,m,l,tr,SAFE,active,cur(),panel0,tam)
 def test_history_preseal_and_full_route_cost_gate(self):
  from .run import compare,PHASES
  t=tape();old=t.pin();r=t.prepare_history(pre());self.assertEqual(t.pin(),old);self.assertEqual(r['kind'],'source_free_history_prediction_before_actual_tick');bad=frame(ev=(0,));bad['tick']=22
  with self.assertRaises(ValueError):t.commit_history(r,bad)
  self.assertEqual(t.pin(),old);t.commit_history(r,frame(ev=(0,)));self.assertNotEqual(t.pin(),old)
  def arm(status,n,dose,tonic):return dict(status=status,counts={k:(n if k=='committed' else 0) for k in PHASES},source_commits=1,route_covered=1,shadow_event_hits=1,final_ledger=dict(spent=dose),actual_tonic_spent=tonic)
  route=arm('qualified_complete_field',8,[3,4],10);event=arm('qualified_complete_field',6,[1,2],9);self.assertTrue(compare(route,event)['strict_full_route_benefit']);event['actual_tonic_spent']=11;self.assertFalse(compare(route,event)['strict_full_route_benefit']);event['status']='global_absolute_horizon_refusal';r=compare(route,event);self.assertTrue(r['completion_regression']);self.assertFalse(r['both_complete_cost_comparison']);self.assertNotIn('event_actual_branch',r)
if __name__=='__main__':unittest.main()
