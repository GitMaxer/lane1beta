"""Only full restored actual panels from interrupted native guard; no fabricated return."""
import json,gzip,collections,math
from pathlib import Path
w=Path(__file__).parent;tag=(__import__('sys').argv[1] if len(__import__('sys').argv)>1 else '2237-color');guard=(w/f'{tag}-guard.log').read_text();n=list(map(json.loads,gzip.open(w/f'{tag}-main.jsonl.gz','rt')));assert ('exit -15'in guard and n[-1]['stage']!='summary') or ('exit 0'in guard and n[-1]['status']=='complete')
h=list(map(json.loads,gzip.open(w.parent/'architecture-ach-type-moderate'/f'{tag}-results'/f'{tag}-main.jsonl.gz','rt')));assert next(z for z in n if z['stage']=='initial_gate')['raw_exact']==32
tr=[z for z in n if z['stage']=='train'];ht=[z for z in h if z['stage']=='train'];assert len(tr)==len(ht)==8
assert all(x['after']['W']==y['after']['W']and x['after']['bank']==y['after']['bank']and x['credits']==y['credits']for x,y in zip(tr,ht))
rr=[z for z in n if z['stage']=='free'];g=collections.defaultdict(list)
for z in rr:g[z['label']].append(z)
complete={k:v for k,v in g.items()if len(v)==32 and sum(z['stage']=='state_restore'and z['label']==k and z['exact']for z in n)==2}
assert 'initial'in complete and 'after_training'in complete and 'cross_sensory'in complete
prior={z['case']:z for z in h if z['stage']=='free'and z['label']=='after_training'};base={z['case']:z for z in complete['after_training']};assert all(z['row']==prior[k]['row']for k,z in base.items())
ids={z['key']:z['ids'] for z in n[0]['cases']}
panels={}
for label,q in complete.items():
 groups=collections.defaultdict(list);untouched=changed=0
 for z in q:
  r=z['row'];groups[r['pair']].append(z);assert r['full_rank'][0]['full_vocabulary_count']==50257
  p=z['preps'][0];m=z['mods'][0];v=p['transport'];assert v['qualified'] and v['original_ids']==ids[z['case']] and m['input_ids']==ids[z['case']]
  mode=m['transport_mode'];view=v['view']
  if mode=='stock' or view==0:
   assert p['native_routed_text_ids']==ids[z['case']] and m['actual_sensory_ids']==ids[z['case']]
   if label!='initial':untouched+=r==base[z['case']]['row']
  else:
   changed+=1;assert m['actual_sensory_ids']==v['transported_ids'] and p['native_routed_text_ids']==(ids[z['case']]if mode=='sensory'else v['transported_ids'])
 pairs={}
 for k,v in groups.items():
  assert len(v)==2;a,b=sorted(v,key=lambda z:z['ctx']);x,y=a['actual_first_read'],b['actual_first_read'];assert x['W_pair_sha']==y['W_pair_sha'] and x['code_ids']==y['code_ids'];avail=x['eventful']and y['eventful'];dx=[u-v for u,v in zip(x['read'],y['read'])]
  pairs[k]={'both':all(z['row']['exact_eos']for z in v),'available':sum(z['row']['full_rank'][0]['eventful']for z in v),'same_poles':a['preps'][0]['poles']==b['preps'][0]['poles'],'same_chosen':a['preps'][0]['chosen_sha']==b['preps'][0]['chosen_sha'],'read_l2':math.sqrt(sum(t*t for t in dx))if avail else None,'midpoint':(x['actual_contrast']+y['actual_contrast'])/2 if avail else None,'half_swing':(y['actual_contrast']-x['actual_contrast'])/2 if avail else None,'qualified':avail and max(x['dot_max_error'],y['dot_max_error'])<1e-4}
 panels[label]={'available':sum(z['row']['full_rank'][0]['eventful']for z in q),'exact':sum(z['row']['exact_eos']for z in q),'both':sum(v['both']for v in pairs.values()),'heldout_both':sum(v['both']for k,v in pairs.items()if k.startswith('heldout')),'transport_changed':changed,'untouched_raw_exact':untouched,'pairs':pairs}
if 'cross_return' in complete:assert panels['cross_return']['untouched_raw_exact']==32
counted=[z for v in complete.values()for z in v]
print(json.dumps({tag:{'free':len(counted),'eval_ticks':sum(z['row']['physical_ticks']for z in counted),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(z['updates']for z in tr),'historical_initial_raw':32,'historical_final_raw':32,'train_W_bank_credit8':True,'scope':'complete restored panels only','excluded_partial_free':len(rr)-len(counted),'guard':guard,'panels':panels}},indent=2))
