"""Only full restored actual panels from an interrupted guard; no full return claim."""
import json,gzip,collections,math
from pathlib import Path
w=Path(__file__).parent;root=w.parent/'architecture-ach-role-context-address';tag='2273-context'
n=list(map(json.loads,gzip.open(w/f'{tag}-main.jsonl.gz','rt')));guard=(w/f'{tag}-guard.log').read_text();assert 'exit -15'in guard and n[-1]['stage']!='summary'
tr=[z for z in n if z['stage']=='train'];assert len(tr)==8 and all(len(z['credits'])==24 for z in tr)
rr=[z for z in n if z['stage']=='free'];g=collections.defaultdict(list)
for z in rr:g[z['label']].append(z)
complete={k:v for k,v in g.items()if len(v)==48 and sum(z['stage']=='state_restore'and z['label']==k and z['exact']for z in n)==2}
assert 'after_training'in complete and 'cross_constant'in complete
hist=list(map(json.loads,gzip.open(root/f'{tag}-results/{tag}-main.jsonl.gz','rt')));h=[z for z in hist if z['stage']=='free'];base=complete['after_training'];fields=('decision_ids','full_rank','physical_ticks','exact_eos','finish_reason')
historical=sum(x['case']==y['case']and x['ctx']==y['ctx']and all(x['row'][k]==y['row'][k] for k in fields)for x,y in zip(base,h));assert historical==48
panels={}
for label,q in complete.items():
 pairs=collections.defaultdict(list)
 for z in q:
  r=z['row'];assert r['full_rank'][0]['full_vocabulary_count']==50257 and z['first_read']['eventful']==r['full_rank'][0]['eventful'];pairs[r['pair']].append(z)
 p=[]
 for key,v in pairs.items():
  assert len(v)==2;lo,hi=sorted(v,key=lambda z:z['ctx']);a,b=lo['first_read'],hi['first_read'];assert a['actor_ids']==b['actor_ids'] and lo['row']['target']==a['actor_ids'][0] and hi['row']['target']==b['actor_ids'][1]
  avail=a['eventful']and b['eventful'];cl=a['actor_scores'][0]-a['actor_scores'][1]if avail else None;ch=b['actor_scores'][0]-b['actor_scores'][1]if avail else None
  p.append({'pair':key,'both_event':avail,'score_dot_qualified':avail and max(a['dot_error'],b['dot_error'])<1e-5,'native_joint_exact':lo['row']['exact_eos']and hi['row']['exact_eos'],'score_straddle':cl>0 and ch<0 if avail else None,'contrast_low':cl,'contrast_high':ch,'contrast_delta':cl-ch if avail else None,'midpoint':(cl+ch)/2 if avail else None,'read_l2':math.sqrt(sum((x-y)**2for x,y in zip(a['read'],b['read'])))if avail else None,'same_poles':lo['preps'][0]['poles']==hi['preps'][0]['poles'],'same_decisions':lo['row']['decision_ids']==hi['row']['decision_ids']})
 panels[label]={'available':sum(z['row']['full_rank'][0]['eventful']for z in q),'exact':sum(z['row']['exact_eos']for z in q),'heldout':sum(z['row']['exact_eos']and z['row']['split']=='heldout'for z in q),'pairs':p}
counted=[z for v in complete.values()for z in v]
print(json.dumps({tag:{'free':len(counted),'eval_ticks':sum(z['row']['physical_ticks']for z in counted),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(z['updates']for z in tr),'history_raw_equal':historical,'scope':'complete restored panels only; overall interrupted','excluded_partial_free':len(rr)-len(counted),'guard':guard,'panels':panels}},indent=2))
