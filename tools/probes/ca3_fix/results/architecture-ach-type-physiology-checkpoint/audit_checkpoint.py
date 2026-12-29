import json,gzip,collections
from pathlib import Path
p=Path(__file__).parent;out={}
for f in sorted(p.glob('*main.jsonl.gz')):
 n=list(map(json.loads,gzip.open(f,'rt')));gate=next(z for z in n if z['stage']=='historical_gate');assert gate['exact']==gate['n']==64
 base={z['case']:z for z in n if z['stage']=='free'and z['label']=='after_training'};assert len(base)==32
 groups=collections.defaultdict(list)
 for z in n:
  if z['stage']=='retry':groups[(z['ctx'],z['mode'])].append(z)
 completed={}
 for k,v in groups.items():
  restor=[z for z in n if z['stage']=='retry_restore'and (z['ctx'],z['mode'])==k and z['exact']];scope=next(z for z in n if z['stage']=='retry_scope'and z['ctx']==k[0]);
  if not restor:continue
  assert len(v)==len(scope['cases']) and {z['case']for z in v}==set(scope['cases'])
  assert all(base[z['case']]['neural'] and not any(t['spikes']for t in base[z['case']]['neural'])for z in v)
  completed[f'{k[0]}-{k[1]}']={'n':len(v),'available':sum(z['row']['full_rank'][0]['eventful']for z in v),'exact':sum(z['row']['exact_eos']for z in v),'same_context':sum(base[z['case']]['preps'][0]['actual_ach_at_prep']==z['preps'][0]['actual_ach_at_prep']for z in v),'same_cue':sum(base[z['case']]['preps'][0]['chosen_sha']==z['preps'][0]['chosen_sha']for z in v)}
 out[f.name]={'complete_modes':completed,'terminal':n[-1]['stage']=='summary','native_count_excluded':True,'last_stage':n[-1]['stage']}
print(json.dumps(out,indent=2))
