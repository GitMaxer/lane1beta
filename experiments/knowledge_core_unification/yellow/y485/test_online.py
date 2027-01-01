import copy,dataclasses
from types import SimpleNamespace
import numpy as np,pytest
from experiments.knowledge_core_unification.yellow.y485.online import *
PIN='a'*64
class Policy:
 identity='b'*64
 def predict(self,r):return dict(status='event_opportunity' if r['pre']['yes'] else 'score_refusal',score=1. if r['pre']['yes'] else 0.,accepted=r['pre']['yes'])

def fixture(budget_multiple=2.):
 c=SimpleNamespace(electrodes=(0,1,2),gains=(1.,2.,3.),positions=(0,1,2,3,4),k=3,width=128,map_sha='c'*64);x=np.zeros((2,128),dtype='f8');x[:,0:5]=[.1,.2,.3,.4,.5];return make_plan(x,(c,c),packet_pin=PIN,policy_pin=Policy.identity,budget_multiple=budget_multiple),x

def frame(t,ev):
 sp=np.zeros((2,1,128),dtype='f4');sp[0,0,0]=ev[0];sp[1,0,0]=ev[1];return dict(tick=t,active=[0,1],spikes=pack(sp),source=pack(np.array([0,1],dtype='i4')))
def tick(plan,state,mode,pre,ev,base=0.,bad_read=False):
 d=propose(plan,state,Policy(),pre,tick=state.next_tick,mode=mode);ds=[deliver(q,np.full((1,128),base,dtype='f4')) for q in d['targets']];rb=[(unpack(v['realized'])[list(plan.electrodes[z])]*np.array(plan.gains[z])).tolist() for z,v in enumerate(ds)]
 if bad_read:rb[0][0]+=1
 s,r=transition(plan,state,d,ds,frame(state.next_tick,ev),rb);return s,dict(pre=pre,receipt=r)

def test_qualified_complete_replay_and_strict_matched():
 p,x=fixture();assert verify_plan(p);check_plan_current(p,x,PIN,p.map_pins,Policy());out=[]
 for mode in ('correct','sham'):
  s=begin(p,10);rows=[]
  for _ in range(2):s,r=tick(p,s,mode,[{'yes':True}]*2,[True,True]);rows.append(r)
  assert s.status=='support_complete' and s.spent==p.nominal
  out.append(audit(p,Policy(),10,mode,rows))
 assert compare_strict(*out)['strict']

def test_missing_event_retry_and_early_stop_not_lexical():
 p,x=fixture();s=begin(p,0);s,r=tick(p,s,'correct',[{'yes':True}]*2,[False,True]);assert s.cursor==(0,1) and r['receipt']['reason'][0]=='missing_current_event';s,r=tick(p,s,'correct',[{'yes':True}]*2,[True,True]);assert s.cursor==(1,2);s,r=tick(p,s,'correct',[{'yes':True}]*2,[True,True]);assert s.status=='support_complete' and s.spent!=p.nominal

def test_readback_and_horizon_refusal():
 p,x=fixture();s=begin(p,0);s,r=tick(p,s,'correct',[{'yes':True}]*2,[True,True],bad_read=True);assert s.cursor==(0,1) and r['receipt']['reason'][0]=='branch_readback_mismatch'
 for i in range(63):s,r=tick(p,s,'correct',[{'yes':False}]*2,[True,True])
 assert s.status=='horizon_refusal' and s.index==64
 with pytest.raises(ValueError):propose(p,s,Policy(),[{'yes':True}]*2,tick=s.next_tick,mode='correct')

def test_numeric_refusal_and_budget():
 p,x=fixture(1.);s=begin(p,0);s,r=tick(p,s,'correct',[{'yes':True}]*2,[True,True],base=1e12);assert s.cursor==(0,0) and s.spent==(0,1) and all(v['status']=='numeric_refusal' for v in r['receipt']['deliveries'])
 s,r=tick(p,s,'correct',[{'yes':True}]*2,[False,False]);s,r=tick(p,s,'correct',[{'yes':True}]*2,[True,True]);assert any(q['route_reason']=='cumulative_dose_refusal' for q in r['receipt']['decision']['pred'])

def test_tampering_and_crossarm_mismatch():
 p,x=fixture();s=begin(p,0);s,a=tick(p,s,'correct',[{'yes':True}]*2,[True,True]);s,b=tick(p,s,'correct',[{'yes':True}]*2,[True,True]);r=audit(p,Policy(),0,'correct',[a,b]);fake=copy.deepcopy(r);fake['rows'][0]['deliveries'][0]['base']=pack(np.ones((1,128),dtype='f4'));assert not compare_strict(r,fake)['strict'];fake=copy.deepcopy(a);fake['receipt']['decision']['pre_sha']='0'*64
 with pytest.raises(ValueError):audit(p,Policy(),0,'correct',[fake,b])
 with pytest.raises(ValueError):check_plan_current(p,x,'d'*64,p.map_pins,Policy())
 with pytest.raises(ValueError):verify_plan(dataclasses.replace(p,scale=p.scale*2))

def test_stock_shadow_never_physical_support_claim():
 p,x=fixture();s=begin(p,0);rows=[]
 for _ in range(2):s,r=tick(p,s,'stock_shadow',[{'yes':True}]*2,[True,True]);rows.append(r)
 assert s.status=='shadow_complete' and s.spent==(0,1) and audit(p,Policy(),0,'stock_shadow',rows)['status']=='shadow_complete'

def test_same_support_and_single_no_contrast():
 p,x=fixture();assert all(np.array_equal(unpack(b.correct)>0,unpack(b.sham)>0) for z in p.batches for b in z)
 c=SimpleNamespace(electrodes=(0,1,2),gains=(1.,2.,3.),positions=(0,),k=3,width=128,map_sha='c'*64);x=np.zeros((2,128),dtype='f8');x[:,0]=.5;p=make_plan(x,(c,c),packet_pin=PIN,policy_pin=Policy.identity);assert all(not b.sham_contrast for z in p.batches for b in z);out=[]
 for mode in ('correct','sham'):
  s,r=tick(p,begin(p,0),mode,[{'yes':True}]*2,[True,True]);out.append(audit(p,Policy(),0,mode,[r]))
 c=compare_strict(*out);assert c['strict'] and c['matched_no_contrast_ticks']==1 and c['matched_contrasting_ticks']==0

def test_missing_actual_dendrite_terminal():
 p,x=fixture();s=begin(p,0);pre=[{'yes':True}]*2;d=propose(p,s,Policy(),pre,tick=1,mode='correct');v=deliver(d['targets'][1],np.zeros(128,dtype='f4'));rb=(unpack(v['realized'])[list(p.electrodes[1])]*np.array(p.gains[1])).tolist();s,r=transition(p,s,d,[None,v],frame(1,[True,True]),[None,rb]);assert s.status=='missing_dendrite_refusal' and s.cursor==(0,1) and r['reason'][0]=='missing_active_dendrite';assert audit(p,Policy(),0,'correct',[dict(pre=pre,receipt=r)])['status']=='missing_dendrite_refusal'

def test_archived_json_roundtrip_and_trailing_ticks():
 import json
 p,x=fixture();s=begin(p,10);rows=[]
 for _ in range(2):s,r=tick(p,s,'correct',[{'yes':True}]*2,[True,True]);rows.append(r)
 archived=json.loads(json.dumps(rows,allow_nan=False));out=audit(p,Policy(),10,'correct',archived);assert out['status']=='support_complete' and out['route_ticks']==2
 z=pack(np.zeros(128,dtype='f4'));d=deliver(z,np.zeros((1,128),dtype='f4'));tail=[dict(frame=frame(13,[False,True]),deliveries=[d,d])]
 assert audit_trailing(out,json.loads(json.dumps(tail)))['physical_ticks']==3
 tail[0]['decision']={}; 
 with pytest.raises(ValueError):audit_trailing(out,tail)
