import copy,itertools,json,math
from fractions import Fraction as F
import numpy as np,pytest
from experiments.knowledge_core_unification.yellow.y501.tonic import *

def chem(t=1,safe=True):return dict(tick=t,phase='awake',atp=[.9,.9] if safe else [.1,.9],ado=[.1,.1],global_ado=.1)
def fixture(n=4):
 g=np.full(128,-10.,dtype='f8');k=np.ones(128);e=np.zeros(128,bool);e[:n]=True;s=np.zeros(128,bool);return g,k,e,s

def test_minimum_exhaustive_oracle():
 rng=np.random.default_rng(42)
 for _ in range(50):
  g,k,e,s=fixture();g[:4]=-rng.uniform(.01,2.1,4);k[:4]=rng.uniform(.1,2.,4);lim=Limits(min_spikes=2,max_spikes=3,per_call_extra=6.,cumulative_extra=8.);r=plan(g,k,e,s,chem=chem(),tick=1,zone=0,limits=lim);costs=[]
  for i in range(4):
   v=(exact(GUARD)+exact(GUARD_PAD)-exact(g[i]))*Q/exact(k[i]);costs.append(v.numerator//v.denominator+1)
  candidates=[sum(costs[i] for i in ids) for n in (2,3) for ids in itertools.combinations(range(4),n) if all(costs[i]<=units(CAP)-units(BASE) for i in ids) and sum(costs[i] for i in ids)<=units(lim.per_call_extra)]
  if not candidates:assert r['status']=='refused'
  else:assert r['status']=='active_planned' and r['extra_units']==min(candidates);assert verify(json.loads(json.dumps(r)))

def test_mandatory_guard_and_near_boundary():
 g,k,e,s=fixture();g[:4]=[-1e-5,-2e-5,-.1,-.2];r=plan(g,k,e,s,chem=chem(),tick=1,zone=0);assert r['mandatory']==[0,1] and np.flatnonzero(unpack(r['predicted_mask'])).tolist()==[0,1];assert r['extra_units']==2
 r=plan(g,k,e,s,chem=chem(),tick=1,zone=0,limits=Limits(max_spikes=1));assert r['reason']=='too_many_near_threshold_cells'
 k[0]=1e-10;r=plan(g,k,e,s,chem=chem(),tick=1,zone=0);assert r['reason']=='mandatory_unreachable'

def test_never_disabled_and_stock_already_active():
 g,k,e,s=fixture();g[:4]=[-.2,-.4,-.6,-.8];g[4:]=100.;k[4:]=0.;r=plan(g,k,e,s,chem=chem(),tick=1,zone=0);assert not np.any(unpack(r['steps'])[~e])
 g[0]=.1;s[0]=True;r=plan(g,k,e,s,chem=chem(),tick=1,zone=0);assert r['status']=='stock' and r['extra_units']==0
 s[0]=False
 with pytest.raises(ValueError):plan(g,k,e,s,chem=chem(),tick=1,zone=0)

def test_budget_chemistry_and_unreachable():
 g,k,e,s=fixture();g[:4]=[-.2,-.4,-.6,-.8];r=plan(g,k,e,s,chem=chem(safe=False),tick=1,zone=0);assert r['reason']=='chemical_refusal'
 r=plan(g,k,e,s,chem=chem(),tick=1,zone=0,limits=Limits(per_call_extra=.125,cumulative_extra=.125));assert r['reason']=='tonic_budget_refusal'
 r=plan(g,k,e,s,chem=chem(),tick=1,zone=0,spent_units=units(24.));assert r['reason']=='tonic_budget_refusal'
 g[:4]=-100;r=plan(g,k,e,s,chem=chem(),tick=1,zone=0);assert r['reason']=='insufficient_reachable_eligible'

def test_same_mass_sham_and_guard_refusal():
 g,k,e,s=fixture();g[:4]=[-.2,-.4,-.6,-.8];a=plan(g,k,e,s,chem=chem(),tick=1,zone=0);b=plan(g,k,e,s,chem=chem(),tick=1,zone=0,mode='sham');assert b['status']=='sham_planned' and b['extra_units']==a['extra_units'] and np.array_equal(np.sort(unpack(a['steps'])),np.sort(unpack(b['steps']))) and b['contrast']
 g[0]=-1e-5;b=plan(g,k,e,s,chem=chem(),tick=1,zone=0,mode='sham');assert b['reason']=='post_permutation_guard_refusal' and b['extra_units']==0

def test_actual_local_event_branch_not_implied():
 g,k,e,s=fixture();g[:4]=[-.2,-.4,-.6,-.8];p=plan(g,k,e,s,chem=chem(),tick=1,zone=0);u=unpack(p['tonic']);m=unpack(p['predicted_mask']);a=after_local(p,u,m,unpack(p['predicted_gap']));assert a['status']=='active_verified'
 sp=np.zeros((2,1,128),dtype='f4');sp[0,0]=m;f=dict(tick=1,active=[0,1],spikes=pack(sp),source=pack(np.array([1],dtype='i4')));assert admit_current(p,a,f,branch_observed=[1.],branch_expected=[1.])['status']=='refused'
 f['source']=pack(np.array([0],dtype='i4'));assert admit_current(p,a,f,branch_observed=None,branch_expected=[1.])['status']=='refused'
 assert admit_current(p,a,f,branch_observed=[1.],branch_expected=[1.])['status']=='current_event_branch_qualified'
 assert admit_current(p,a,f,branch_observed=[0.],branch_expected=[0.])['status']=='refused'
 b=after_local(p,u,np.zeros_like(m),unpack(p['predicted_gap']));assert b['status']=='native_local_refusal'
 u=u.copy();u[4]=2.;b=after_local(p,u,m,unpack(p['predicted_gap']));assert not b['safe_actual_dose'] and b['status']=='native_local_refusal'
 
def test_exact_replay_tamper_and_matched_control():
 g,k,e,s=fixture();g[:4]=[-.2,-.4,-.6,-.8];out=[]
 for mode in ('active','sham'):
  p=plan(g,k,e,s,chem=chem(),tick=1,zone=0,mode=mode);a=after_local(p,unpack(p['tonic']),unpack(p['predicted_mask']),unpack(p['predicted_gap']));out.append([dict(plan=p,local=a,branch_base_sha='a'*64,branch_dose=(1,2))])
 assert compare_strict(*out)['strict'] and compare_strict(*out)['contrasting_matched']==1
 out[1][0]['branch_dose']=(1,3);assert not compare_strict(*out)['strict']
 p=copy.deepcopy(out[0][0]['plan']);p['extra_units']+=1;p['sha']=digest({k:v for k,v in p.items() if k!='sha'})
 with pytest.raises(ValueError):verify(p)
 with pytest.raises(ValueError):plan(g,k,e,s,chem=chem(2),tick=1,zone=0)
