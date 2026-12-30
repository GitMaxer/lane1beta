"""Detached fixture from exact old raw proving new wrapper gate and audit checks."""
import argparse,copy,json
from pathlib import Path
from continuity_reference import ContinuityReference,CONTROL_NAMES
from run_continuity import source_clone,PLANS
from audit_continuity import verify_receipts
def require(v,m):
 if not v:raise RuntimeError(m)
def test(prior,window_prior):
 ref=ContinuityReference(prior,window_prior);f=source_clone(ref)
 require(f.__globals__['POLICIES']==PLANS and len(PLANS)==3 and all(p.cap==2 for p in PLANS),'three same-cap plans')
 require(not ref.control_result()['all_historical_control_observations_exact'],'control gate not initially qualified')
 old=[]
 for l in window_prior.open():
  r=json.loads(l)
  if r['stage']=='panel' and r.get('arm') in CONTROL_NAMES:
   r=copy.deepcopy(r)
   for t in r['actual_window_policy']:
    t['arm_plan']=r['arm'];t['continuity_receipt']=None
   ref.observe(r);old.append(r)
 gate=ref.control_result();require(gate['all_historical_control_observations_exact'],'old unchanged full raw observed exact positive fixture')
 # Synthetic metadata receipt built from historical ACTUAL raw frames: fixture
 # tests audit verifier sensitivity, not new actual carry evidence.
 x=next(r for r in old if r['arm']=='fixed_1plus1')
 v=copy.deepcopy(x);t=v['actual_window_policy'][0];p=v['receipts'][0];fr=[z for z in v['events']if z['stage']=='physical'and not z['prep']]
 require(len(fr)==2,'old exact two tick fixture')
 origin=fr[0]['active'];rows=[]
 for i,z in enumerate(fr):
  rows.append(dict(tick=z['tick'],phase_before='awake',phase_after='awake',token_onset=i==0,native_auto_lock_phase='awake',native_requested_route=None,origin_route=origin,carried=False,applied_route=None,actual_active_route=z['active'],transition_invalidates_carry=False))
 t['continuity_receipt']=dict(carry=False,physical_ticks=2,window_ticks=[1,1],origin_route=origin,actual_ticks=rows)
 require(verify_receipts(v,PLANS[0],gate),'old exact split control, synthetic metadata shape positive fixture')
 broken=copy.deepcopy(v);broken['actual_window_policy'][0]['continuity_receipt']['actual_ticks'][1]['actual_active_route']=origin
 try:verify_receipts(broken,PLANS[0],gate)
 except RuntimeError:pass
 else:raise AssertionError('false physical route receipt accepted')
 changed=ContinuityReference(prior,window_prior)
 for r in old:
  z=copy.deepcopy(r)
  if z is not None and z['key']==old[0]['key'] and z['arm']==old[0]['arm']:z['ranks'][0]['score_f32_sha256']='bad'
  changed.observe(z)
 require(not changed.control_result()['all_historical_control_observations_exact'],'changed score gate refuses')
 print('PASS frozen private clone / exact historical control gate / altered-score refusal / synthetic audit metadata physical frame mismatch refusal; no native owner')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--prior',type=Path,required=True);p.add_argument('--window-prior',type=Path,required=True);a=p.parse_args();test(a.prior,a.window_prior)
