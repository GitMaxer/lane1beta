"""Portable actual FIT evidence/speech qualification audit, no native ticks."""
import argparse,json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.yellow.y511.fixture import fixture
from experiments.knowledge_core_unification.yellow.y466.capture import key
from experiments.knowledge_core_unification.yellow.y466.audit import _rows
from experiments.knowledge_core_unification.hkb.bound_world import record
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y511.audit import carrier,qual
from .fit_stage import exact_pair

def summarize(x):
 body,m,states,src,fits,held=fixture(x['seed']);ticks=sum(r['ticks'] for r in x['training']);attempts=score_rows=0
 h=x.get('historical_A',{});qA=QualifiedPacket.issue(m,key(src[0]['id']))
 if 'anchor' in h:ticks+=carrier(qA,h,h['anchor'],8,'anchor')['ticks']
 if 'carrier' in h:ticks+=carrier(qA,h,h['carrier'][0],8,'measured')['ticks']
 def read(r):
  nonlocal ticks,attempts,score_rows
  _rows(r);ticks+=r['report']['physical_ticks'];attempts+=len(r['report']['rows']);score_rows+=len(r['rows'])
 read(x['A_original_baseline'])
 for r in x['fit'].values():read(r)
 assert x['fresh_no_held_before_seal']
 if 'extension' in x:
  record(body,'obs-'+src[1]['id'],src[1]['id'],states[src[1]['id']]);m=m.refresh();assert x['extension']['after_generation']==m.generation
 if x.get('protected_history_admitted'):assert x['historical_A_numeric_drift']<=1e-8 and x['stale_historical_read_refusal']['refused']
 result=dict(seed=x['seed'],status=x['status'],history=h.get('status'),protected_history_admitted=x.get('protected_history_admitted',False),robust_refused=x.get('robust_refused'),rounds=[],held={},same_support=x.get('same_support'))
 if 'robust_protocol' not in x:
  assert not x['cases'];result.update(physical_ticks=ticks,native_attempts=attempts,score_rows=score_rows,planned_held=64,actual_held=0);return result
 assert x['robust_protocol']['durations']==[0,8]
 if 'robust_anchor' in x:
  q=QualifiedPacket.issue(m,key(src[0]['id']));ticks+=carrier(q,x,x['robust_anchor'],8,'anchor')['ticks']
 finalfit=x['fit'].get('D_joint',x['fit']['D_committed']);teacher={}
 for c,r in zip(fits,finalfit['report']['rows'],strict=True):assert r['completed_correct'];teacher[c['phase']]=r['decision_ids'][0]
 witnessed=set()
 def register(c,r,scope):
  rr=r['rows'];assert rr and rr[0]['id']==c['id'];t=teacher[c['phase']]
  for row in rr:
   p=row['position'];ev=row['event'] and row['native_eventful']
   if not ev:continue
   if p==0:y=t
   elif p==1 and rr[0]['selected']==t and rr[0]['event'] and rr[0]['native_eventful']:y=50256
   else:continue
   witnessed.add((scope,c['id'],p,row['x']['sha'],y,row['scores_sha'],row['selected'],rr[0]['selected'] if p==1 else None))
 for c in fits[:2]:register(c,dict(rows=[v for v in x['A_original_baseline']['rows'] if v['id']==c['id']]),'historical_A_FIT')
 def physical_arm(a,c,plan):
  nonlocal ticks
  q=QualifiedPacket.issue(m,key(c['source']));b=carrier(q,plan,a['carrier'][0],8,a['mode'])
  if a['status']=='complete':read(a['read'])
  else:ticks+=b['ticks']
  return b
 def panel(docs):
  for v in docs:
   c=v['case'];assert c in json.loads(json.dumps(fits));read(v['lexical0']);register(c,v['lexical0'],'current_lexical0')
   plan=x['robust_plans'][c['source']];a=physical_arm(v['carrier_lexical'],c,plan);b=physical_arm(v['measured'],c,plan)
   strict=exact_pair(v['carrier_lexical'],v['measured']) and len(v['measured']['transport'])==1 and v['measured']['transport'][0]['meta'] is not None and v['measured']['transport'][0]['meta']['status']=='typed_physical_bridge'
   assert strict==v['strict_current_measured']
   if strict:register(c,v['measured']['read'],'current_measured8')
 panel(x.get('robust_initial',[]))
 for rr in x.get('robust_rounds',[]):
  panel(rr.get('fit',[]))
  result['rounds'].append({k:v for k,v in rr.items() if k in ('index','status','reason','norm','lower','margin','actual_increment','total_A_norm','all_complete','added_evidence','post_margins','candidate_sha')})
 for e in x.get('robust_evidence',[]):
  assert (e['scope'],e['case_id'],e['position'],e['x']['sha'],e['target'],e['acquired_score_sha'],e['actual_selected'],e['actual_prefix']) in witnessed
  if e['position']==1:assert e['earned_prefix'] and (e['already_native_eos']!=e['corrective_eos']) and e['target']==50256
 if x['status']!='complete':
  assert not x.get('held_arms');result.update(physical_ticks=ticks,native_attempts=attempts,score_rows=score_rows,planned_held=64,actual_held=0,evidence=len(x.get('robust_evidence',[])));return result
 assert x['B_restored_exact'] and x['seal']['fit_only'] and x['seal']['held_candidates_not_tuned'] and x['seal']['total_A_norm']<=x['robust_protocol']['stock_cap']+1e-8 and x['seal']['increment']<=x['robust_protocol']['increment_cap']+1e-8
 rr=x['robust_rounds'][x['seal']['round']];assert rr['all_complete'] and min(rr['post_margins'])>=.02
 result['robust_seal']=x['seal'];nheld=0
 for arm,pan in x['held_arms'].items():
  out=[];result['held'][arm]=out
  for p,c in zip(pan['cases'],held,strict=True):
   assert p['case']==json.loads(json.dumps(c));rd=p['original_lexical']['read'];read(rd);nheld+=1;r=dict(id=c['id'],phase=c['phase'],original_correct=rd['report']['completed_correct']==1,arms={});out.append(r);matched={}
   for a in p['arms']:
    b=physical_arm(a,c,p);mode=a['mode'];r['arms'][mode]=b
    if a['status']!='complete':continue
    nheld+=1;z=a['read']['report']['rows'][0];first=z['decision_ids'][0] if z['decision_ids'] else None;other='B' if c['phase']=='A' else 'A';meta=a['transport'][0]['meta']
    b.update(output=z['observed_output'],correct=z['completed_correct'],eos=z['learned_eos'],first_target=first==teacher[c['phase']],first_opposite=first==teacher[other],opposite_complete=z['observed_output']==next(s['answer'] for s in src if s['phase']==other) and z['learned_eos'],field_transport=bool(meta is not None and meta.get('status')=='typed_physical_bridge'),counterfactual=bool(meta is not None and meta.get('status')=='counterfactual_amplitude_swap'))
    matched[mode]=a
   if all(k in matched for k in ('carrier_lexical','measured','mask_only','amplitude_swap','neutral','sham')):
    r['strict_current']=all(exact_pair(matched['carrier_lexical'],matched[k]) for k in ('measured','mask_only','amplitude_swap','neutral')) and r['arms']['sham']['receipt_status']=='refused' and r['arms']['sham']['physical_mass']==r['arms']['carrier_lexical']['physical_mass']
   else:r['strict_current']=False
 result.update(physical_ticks=ticks,native_attempts=attempts,score_rows=score_rows,planned_held=64,actual_held=nheld,evidence=len(x['robust_evidence']));return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('inputs',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[summarize(json.loads(f.read_text())) for f in a.inputs];a.out.write_text(json.dumps(rows,indent=2,allow_nan=False))
