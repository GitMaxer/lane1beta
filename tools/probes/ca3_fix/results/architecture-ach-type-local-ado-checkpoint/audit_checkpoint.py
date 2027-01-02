import json,gzip,collections,statistics
from pathlib import Path
p=Path(__file__).parent;out={}
for f in sorted(p.glob('*main.jsonl.gz')):
 n=list(map(json.loads,gzip.open(f,'rt')));h=next(z for z in n if z['stage']=='historical_comparison');assert h['exact']==32 and h['n']==32
 gates=[z['exact']for z in n if z['stage']=='train_gate'];assert len(gates)==8 and all(g['credit'] and all(g['after_fields'][k] for k in ('clock','W','bank','ach'))for g in gates)
 scopes={(z['ctx'],int(k)):v for z in n if z['stage']=='retry_scope'for k,v in z['groups'].items()};groups=collections.defaultdict(list)
 for z in n:
  if z['stage']=='retry':groups[(z['ctx'],z['best'],z['mode'])].append(z)
 output={}
 for k,v in groups.items():
  if not any(z['stage']=='retry_restore'and (z['ctx'],z['best'],z['mode'])==k and z['exact']for z in n):continue
  q=next(z for z in n if z['stage']=='retry_intervention'and (z['ctx'],z['best'],z['mode'])==k);assert {z['case']for z in v}==set(scopes[k[:2]]) and all(z['same_context_cue']for z in v)
  peaks=[]
  for z in v:
   m=collections.defaultdict(int)
   for t in z['neural']:m[t['clock']]+=t['spikes']
   peaks.append(max(m.values(),default=0))
  output[str(k)]={'n':len(v),'available':sum(z['row']['full_rank'][0]['eventful']for z in v),'exact':sum(z['row']['exact_eos']for z in v),'same_context_cue':len(v),'total_Ado_delta':q['actual_drop'],'peak_pyr_median':statistics.median(peaks),'peak_pyr_max':max(peaks),'first_zone':[next((t['zone']for t in z['neural']if t['spikes']),None)for z in v]}
 out[f.name]={'complete_restored_groups':output,'terminal':n[-1]['stage']=='summary','native_count_excluded':True}
print(json.dumps(out,indent=2))
