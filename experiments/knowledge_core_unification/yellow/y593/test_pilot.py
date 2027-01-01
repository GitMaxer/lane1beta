"""Detached pilot lock/projection/delayed-resource custody tests."""
import json,copy,unittest
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import digest,pack,unpair
from .compare import archive_original_exact,shadow_exact,append_no_dose,compare_qualified
def fake_raw(owner='a'*64):
 s=dict(owner_sha=owner,root_sha='b'*64,action_sha='c'*64,tick=61,n_zones=4,kind='observed_current')
 pre=dict(scope=s,sha=digest(s),zone=0,input_sha='d'*64,pool_sha='e'*64,gap=[1.],slope=[1.],eligible=[True],stock=[False],chem={'tick':61},physical_authority=False)
 return dict(receipt=dict(frame={'tick':61,'active':[0,1]},qualified=[False]*4,deliveries=[None]*4),branch_rows=[{'raw_input':[.1]}],local_rows=[dict(pre=pre,approval=dict(stage_sha=digest(owner),current_sha=pre['sha'],sha=digest(pre),status='conditional_tonic_for_current_native_preview',units=1),after=dict(stage_sha=digest(owner),approval_sha=digest(pre),sha=digest([owner]),actual_units=1),native_s=[1.])],stock_rows=[dict(pre=pre,sha=digest(pre),verified=True)],joint_local_group=dict(stage_sha=digest(owner),sha=digest(owner),verified=True),stage_sha=digest(owner),measured_branch=[1.],actual_tonic_units=0,resource=dict(scope=s,sha=digest(s),post={'atp':[.8]*4},load_witness={'load':[.2]*4},pre_sha='p',frame_sha='f',physical_authority=False))
class Tests(unittest.TestCase):
 def test_fixed_compact_lock(self):
  r=json.loads((Path(__file__).parent/'pilot_lock.json').read_text());self.assertEqual(r['sha'],digest({k:v for k,v in r.items() if k!='sha'}));self.assertEqual((r['seed'],r['tick'],r['prefix_coordinates'],r['requested_coordinates']),(28501,61,0,4));self.assertEqual((r['original_subset'],r['alternate_subset']),([1],[3]));self.assertEqual((r['original_nominal_current_units'],r['alternate_nominal_current_units']),(1010664,1091133));self.assertTrue(r['geometry_plus_dose']);self.assertFalse(r['physical_authority'])
 def test_cross_process_owner_scope_only_normalization(self):
  a=fake_raw();b=fake_raw('f'*64);r=archive_original_exact(a,b,False);self.assertTrue(r['physical_receipt_exact']);self.assertFalse(r['full_raw_exact'])
  with self.assertRaises(ValueError):archive_original_exact(a,b,True)
  self.assertTrue(archive_original_exact(a,a,True)['full_raw_exact'])
  bad=copy.deepcopy(b);bad['branch_rows'][0]['raw_input']=[.2]
  with self.assertRaises(ValueError):archive_original_exact(a,bad,False)
  bad=copy.deepcopy(b);bad['local_rows'][0]['pre']['pool_sha']='x'
  with self.assertRaises(ValueError):archive_original_exact(a,bad,False)
 def test_shadow_scope_different_plan_same_actual(self):
  a=fake_raw();b=fake_raw('f'*64);b['receipt']['decision']={'plan':'other'}
  self.assertTrue(shadow_exact(a,b));b['actual_tonic_units']=1
  with self.assertRaises(ValueError):shadow_exact(a,b)
 def test_no_dose_absolute_ledger_after_actual_facts(self):
  from experiments.knowledge_core_unification.yellow.y562.test_epoch import fixture,synthetic
  from experiments.knowledge_core_unification.yellow.y556.map import choose
  from experiments.knowledge_core_unification.yellow.y557.plan import build,start,choices,propose,transition
  from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,validate
  q,m,tt=fixture(59301);g=choose(q.packet.h()>0,(7,)*4,(True,)*4,active_cap=2);cc,p=build(q,m,g,tt);l=begin(q,m,100,p.budget,p.scale);s=start(p,100);ss=choices(p,s,(True,)*4)[0]['subset'];s,r=synthetic(p,s,ss);l1=append_epoch(q,m,l,g,p,[r]);v,seen=validate(q,m,l1)
  d=propose(p,s,(True,)*4,());fr=dict(tick=s.next_tick,active=[0,1],spikes=pack(np.zeros((4,1,128),'f4')),source=pack(np.full((1,128),-1,'i8')));ns,rr=transition(p,s,d,[None]*4,fr,[None]*4)
  l2=append_no_dose(q,m,l1,p,s,rr);v2,seen2=validate(q,m,l2);self.assertEqual(l2.next_tick,l1.next_tick+1);self.assertEqual(l2.spent,l1.spent);self.assertEqual(l2.budget,l1.budget);self.assertEqual(v2.tobytes(),v.tobytes());self.assertEqual(seen2.tobytes(),seen.tobytes())
  bad=copy.deepcopy(rr);bad['decision']['subset']=[1]
  with self.assertRaises(ValueError):append_no_dose(q,m,l1,p,s,bad)
 def test_actual_delayed_comparison_no_pure_geometry(self):
  lock=dict(tick=61,requested_facts_sha='facts',requested_coordinates=4,original_global_budget=[2,1])
  def st(load,atp=.8,applied=None):
   return dict(atp=[atp]*4,ado=[.1]*4,zone_load=load if applied is None else applied,effective_load=load,previous_load=load,previous_ca_by_zone=[.1]*4,previous_ca=.1,global_ado=.1)
  def arm(m,load,nextload,atp):
   cur=st(load);nxt=st(nextload,atp,load)
   return dict(status='qualified_current_and_next_no_drive',owner_sha='owner',root_sha='root',requested_facts_sha='facts',current_tick=61,next_tick=62,stimulus_sha='stim',actual_ledger=dict(budget=[2,1],current_mass=m,current_spent=m,after_no_drive_spent=m,remaining_budget=[1,1],remaining_nominal_pending=[1,2],measured_error=1e-5),committed=dict(resource={'post':cur},actual_tonic_units=2),next=dict(resource={'post':nxt}))
  a=arm([1,4],[.2]*4,[.3]*4,.79);b=arm([1,3],[.3]*4,[.3]*4,.78);r=compare_qualified(a,b,lock);self.assertFalse(r['same_current_mass']);self.assertFalse(r['pure_geometry_authority']);self.assertFalse(r['energy_authority']);self.assertFalse(r['complete_route_authority'])
  bad=copy.deepcopy(b);bad['next']['resource']['post']['zone_load']=[.2]*4
  with self.assertRaises(ValueError):compare_qualified(a,bad,lock)
if __name__=='__main__':unittest.main()
