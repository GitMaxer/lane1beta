"""Independent scalar receipt verification for native_pair. Never equate
admitted writes or physical analog changes with acquired language skill.
"""
import argparse,json,math
from pathlib import Path
from homeostatic_gate import arm_gate,prior_gate
from native_campaign import aggregate
from native_acquisition import totals
from native_feedback import DECK,NAMES
from feedback_credit import select_blocks

def verify(d):
 assert d['version']=='AGN9B-v5-feedback' and d['rollback'] and d['restored'] and d['stochastic'] and not d['quick']
 assert all(len(r)==7 and sum(r)==64 and min(r)>0 for r in d['topology']) and len(d['topology'])==d['columns']
 panels=d['phase_panels'];by={p['stage']:p for p in panels};assert len(by)==len(panels)==18
 for p in panels:
  assert p['ticks']==p['history']+sum(4*len(r['metrics']) for r in p['rows'])+len(p['restored_physical'])
  assert 0<=p['max_realized_margin_error']<2e-4 and all(p['restored_physical'])
  for r in p['rows']:
   for a in r['metrics']:
    x=r['retention'][a];assert x['total']==4 and 0<=x['spike_exact']<=4 and 0<=x['mesh_exact']<=4
    x,y=r['context_retention'][a];assert 0<=x<=y
 assert sum(p['ticks'] for p in panels)==d['actual_ticks']
 assert sum(p['predictor_slots'] for p in panels)==d['realized_margin_slots']
 assert max(p['max_realized_margin_error'] for p in panels)==d['max_realized_margin_error']
 assert sum(len(p['restored_physical']) for p in panels)==1
 checks=[c for p in panels for r in p['rows'] for c in r['checks']]
 for k,v in d['checks'].items():assert v==sum(c[k] for c in checks)
 assert d['checks']['common_noise_slots']==d['checks']['background_mask_equal']
 sealed=[];new=[]
 for i,t in enumerate(d['training']):
  name=NAMES[i];assert t['stage']==name
  fb=by['agn9b-feedback-fit'+name];winners,decisions=select_blocks(fb,t['feedback_candidates'],d['columns']);assert winners==t['feedback_winners'] and decisions==t['feedback_decisions']
  cal=by['agn9b-cal'+name];con=by['agn9b-confirm'+name];old=by.get('agn9b-prior'+name)
  decisions=[]
  for k,kind,scale in DECK:
   fast,compact=arm_gate(cal,k+'_fast'),arm_gate(cal,k+'_compact');changed=any(r['changed'] for r in t['proposals'][k]);eligible=bool(changed and fast['calibrated'] and compact['calibrated'])
   decisions.append(dict(name=k,kind=kind,scale=scale,changed=changed,eligible=eligible,fast=fast,compact=compact))
  assert decisions==t['decisions']
  good=[x for x in decisions if x['eligible']];picked=max(good,key=lambda x:(x['compact']['gain'],-x['scale'],x['name'])) if good else None
  assert t['picked']==bool(picked)
  chosen=picked or max(decisions,key=lambda x:(x['compact']['gain'],x['changed'],-x['scale'],x['name']));assert chosen==t['chosen']
  fa,co,sh=(arm_gate(con,k) for k in ('fast','compact','sham'));beats=co['gain']>max(0.,sh['gain'])+1e-12
  assert t['confirm']==dict(fast=fa,compact=co,sham=sh,beats_sham=beats)
  oldok,prior=prior_gate(old,'compact',sealed);fastold,fastprior=prior_gate(old,'fast',sealed)
  assert (oldok,prior,fastold,fastprior)==(t['old_ok'],t['prior'],t['fast_old_ok'],t['fast_prior'])
  cap=all(x['capacity_ok'] for x in t['witness']);assert cap==t['capacity_ok']
  admitted=bool(picked and fa['calibrated'] and co['calibrated'] and beats and cap and oldok and fastold);assert admitted==t['admitted']
  if admitted:assert t['actual_update_norm']>1e-12;sealed.append(i)
  else:assert t['actual_update_norm']==0.
  assert all(0<=r<=4 for r in t['stable_ranks']) and all(0<=r<=32 for r in t['witness_ranks'])
  new.append(dict(stage=name,feedback_candidates=len(t['feedback_candidates']),feedback_winners=[x['arm'] for x in winners],cal_candidates=len(good),chosen=chosen['name'],cal_gain=chosen['compact']['gain'],cal_phases=chosen['compact']['positive_phases'],cal_context=[chosen['compact']['context_sign_retained'],chosen['compact']['context_sign_available']],confirm_gain=co['gain'],confirm_phases=co['positive_phases'],confirm_context=[co['context_sign_retained'],co['context_sign_available']],sham_gain=sh['gain'],admitted=admitted,actual_update_norm=t['actual_update_norm']))
 assert d['sealed']==[NAMES[i] for i in sealed]
 for i,name in enumerate(NAMES):
  p=by['agn9b-held'+name];a=aggregate(p);assert a==d['held'][name]['metrics'];prior=totals(p,'afterB');assert prior==d['held'][name]['final_retention']
  gain=a['after']['score']-a['before']['score'];assert math.isclose(gain,d['held'][name]['own_gain'],abs_tol=1e-12)
  acq=bool(i in sealed and gain>1e-12 and a['after']['distinct']>0 and a['after']['score']>a['sham']['score']+1e-12);ret=bool(prior['spike_exact']==prior['mesh_exact']==prior['total'] and prior['old_distinct_pairs']>0)
  assert d['held'][name]['acquired_held']==acq and d['held'][name]['retained_after_all']==bool(acq and ret)
 assert d['three_skill_retention']==bool(len(sealed)==3 and all(x['retained_after_all'] for x in d['held'].values()))
 return dict(seed=d['seed'],device=d['device'],actual_ticks=d['actual_ticks'],sealed=d['sealed'],receipt_verified=True,max_realized_margin_error=d['max_realized_margin_error'],stages=new,held={k:{'gain':v['own_gain'],'acquired':v['acquired_held'],'retained':v['retained_after_all']} for k,v in d['held'].items()},three_skill_retention=d['three_skill_retention'],memory_bytes=d['memory_bytes'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('receipt',type=Path);a=p.parse_args();print(json.dumps(verify(json.loads(a.receipt.read_text())),indent=2,allow_nan=False))
