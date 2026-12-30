"""Independent streaming-safe audit of exact actual native W path-length and free EOS."""
import argparse,base64,gzip,hashlib,json,math
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from equal_dose import ABS_TOL,REL_TOL,FRACTION,ROLES
def req(v,m):
 if not v:raise RuntimeError(m)
def key(r):return tuple(r[k]for k in ('lesson_id','position','role','target'))
def read(path):
 with (gzip.open(path,'rt')if path.suffix=='.gz'else path.open())as f:
  for line in f:
   try:yield json.loads(line)
   except json.JSONDecodeError:break
def audit(path):
 arms=defaultdict(lambda:dict(live=[],wr=[],panels=[],training=[],writes=[],traces=[],credits=[],teacher=[]))
 baseline={};start=anchor=terminal=None
 for r in read(path):
  stage=r['stage'];arm=r.get('credit_arm')
  if stage=='start':start=r
  elif stage=='same_owner_anchor':anchor=r
  elif stage=='terminal':terminal=r
  elif stage in ('arm_start','arm_restored'):arms[r['arm']][stage]=r
  elif stage=='panel':
   # Independently validate every unmasked full-vocab raw native score.
   for r0,receipt in zip(r['ranks'],r['receipts']):
    b=base64.b64decode(r0['score_f32_b64'],validate=True);v=np.frombuffer(b,dtype='<f4')
    req(len(v)==50257 and np.isfinite(v).all() and hashlib.sha256(b).hexdigest()==r0['score_f32_sha256'],'full vocab score')
    if r0['eventful']:req(int(v.argmax())==r0['winner']==receipt['argmax'],'actual native full winner')
   before=r['actual'];want=r['expected'];phys=[e for e in r['events']if e['stage']=='physical'];ticks=[e['tick']for e in phys]
   req(len(ticks)==before['physical_ticks']and (not ticks or ticks==list(range(ticks[0],ticks[0]+len(ticks)))),'full physical clock')
   case=next(z for z in start['cases']if z['key']==r['key'])
   if want is not None:req(r['exact']==(before['decision_ids']==want and before['learned_eos'] and before['eventless_decisions']==0 and before['observed_output'].strip()==case['response']),'full exact learned EOS')
   if r['tag']=='negative':req(not any(x['stage']=='scoped_selected_row'and x['authority']for x in r['scoped']),'negative authority')
   q=dict(key=r['key'],split=r['split'],tag=r['tag'],exact=r['exact'],first_eventful=r['ranks'][0]['eventful'],first=r['ranks'][0]['winner'],expected=want,learned_eos=before['learned_eos'],clock_ticks=before['physical_ticks'],owner=r['owner_after'])
   if arm:arms[arm]['panels'].append(q)
   else:baseline.setdefault(r['tag'],[]).append(q)
  elif arm:
   group={'live_W':'live','writer':'wr','training':'training','scoped_ca3_write':'writes','scoped_native_trace':'traces','native_pair_credit':'credits','teacher_prefix':'teacher'}.get(stage)
   if group:arms[arm][group].append(r)
   elif stage in ('calibration_end','dose_terminal','arm_terminal','actual_terminal_W_delta'):arms[arm][stage]=r
 req(start and start['seed']==3677 and start['shared_credit_source']=='222ecf8da2bfefef2aa0f13bc231c1d1cec9347c','fixed seed/shared source')
 out=dict(seed=start['seed'],terminal=terminal,baseline={k:dict(n=len(v),exact=sum(x['exact'] is True for x in v),physical_ticks=sum(x['clock_ticks']for x in v))for k,v in baseline.items()},arms={})
 if not anchor:return out
 req(len(baseline['post-A'])==24 and all(x['exact']for x in baseline['post-A'])and len(baseline['pre-A-same-mode'])==24 and not all(x['exact']for x in baseline['pre-A-same-mode']),'strict acquired A24, not pre-acquired')
 cases={c['key']:c for c in start['cases']}
 reference=arms['slack_compensated']['live']
 target={r:FRACTION*math.fsum(x['applied_native_norm']for x in reference if x['role']==r)for r in ROLES}
 for arm,a in arms.items():
  complete=(a.get('calibration_end')if arm=='slack_compensated'else a.get('arm_terminal'))and a.get('arm_restored')
  if not complete:
   out['arms'][arm]={'status':'PARTIAL','positions':len(a['live'])};continue
  for st in ('arm_start','arm_restored'):
   r=a[st];req(r['owner']==anchor['owner']and r['clock']==960 and r['sidecar']==anchor['sidecar']and r['rng']==anchor['rng'],'identical A owner/RNG/clock')
  req(a['arm_restored']['bank']==anchor['bank'],'same restored actual bank')
  live=a['live'];wr=a['wr']
  req(len(live)==len(wr)==192 and len(a['training'])==3 and sum(x['physical_ticks']for x in a['training'])==960,'exact physical training slots')
  req(len(a['writes'])==len(a['traces'])==len(a['credits'])==96,'exact source/teacher slots')
  for w,t,c in zip(a['writes'],a['traces'],a['credits']):
   req(w['row']==t['row']and w['source']==t['source']and t['actual_training_target_ids']==cases[w['source']]['response_ids']+[50256]and [z['target_token_id']for z in c['actual']]==t['actual_training_target_ids'],'source verified native teacher write')
  applied=defaultdict(list);counts=defaultdict(Counter)
  for i,(l,w) in enumerate(zip(live,wr)):
   d=l['applied_native_norm'];r=l['role']
   req(key(l)==key(reference[i]) and l['lesson_id']==w['lesson_id']and l['position']==w['position'] and l['target']==w['target'] and l['scored']==w['scored'] and l['w_before']==w['w_before']and l['w_after']==w['w_after']and abs(d-w['w_applied'])<=1e-6,'actual writer receipt matched')
   if not l['scored']:req(d==0 and l['w_before']==l['w_after'],'eventless no update')
   if arm!='slack_compensated':
    req(math.fsum(applied[r])+d<=target[r]+2e-5,'rounded actual ceiling')
    req(abs(l['dose']['actual_prefix']-(math.fsum(applied[r])+d))<1e-10,'independent chronological actual dose')
    if l['scored'] and arm in ('phase_capped','sham_capped') and r=='ONSET':
     c=l['phase_error'];req(abs(c['candidate_norm']/c['native_norm']-1)<2e-6,'matched error norm')
     if arm=='sham_capped':req(abs(c['matched_cosine']-c['actual_cosine'])<2e-6 and abs(c['sham_norm']/c['native_norm']-1)<2e-6,'matched sham angle and norm')
   applied[r].append(d);counts[r]['eventful']+=int(l['scored']);counts[r]['nonzero']+=int(d>0)
  actual={r:math.fsum(applied[r])for r in ROLES}
  row=dict(status='COMPLETE',actual=actual,total=math.fsum(actual.values()),event_counts=counts,w_path_by_wave=[math.fsum(q['applied_native_norm']for q in live[i:i+64])for i in (0,64,128)])
  if arm!='slack_compensated':
   q=all(abs(actual[r]-target[r])<=max(ABS_TOL,REL_TOL*target[r])for r in ROLES)
   req(q==a['dose_terminal']['qualified'] and all(abs(actual[r]-a['dose_terminal']['actual'][r])<1e-10 for r in ROLES),'actual terminal equal dose')
   req(Counter(x['tag']for x in a['panels'])=={'final-A':24,'final-B':24,'negative':3},'complete full free panels')
   row.update(dose_qualified=q,underfill={r:target[r]-actual[r]for r in ROLES},case_results=a['panels'],terminal=a['arm_terminal'],delta=a['actual_terminal_W_delta'],specific_retention=[x['key']for x in a['panels']if x['tag']=='final-A'and x['exact']],A_exact=sum(x['exact']for x in a['panels']if x['tag']=='final-A'),B_exact=sum(x['exact']for x in a['panels']if x['tag']=='final-B'))
  out['arms'][arm]=row
 target_arms=('slack_capped','phase_capped','sham_capped')
 out['common_target']=target
 out['equal_dose_qualified']=all(out['arms'].get(arm,{}).get('dose_qualified',False)for arm in target_arms)
 # Also enforce actual arm-to-arm closeness (not merely each target).
 if out['equal_dose_qualified']:
  out['equal_dose_qualified']=all(max(out['arms'][a]['actual'][r]for a in target_arms)-min(out['arms'][a]['actual'][r]for a in target_arms)<=max(ABS_TOL,REL_TOL*target[r])for r in ROLES)
  out['actual_total_spread']=max(out['arms'][a]['total']for a in target_arms)-min(out['arms'][a]['total']for a in target_arms)
  out['equal_dose_qualified'] &= out['actual_total_spread']<=max(ABS_TOL,REL_TOL*math.fsum(target.values()))
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 d=audit(a.input);a.out.write_text(json.dumps(d,indent=2,allow_nan=False));print('status',d['terminal'],'equal_dose_qualified',d.get('equal_dose_qualified'))
