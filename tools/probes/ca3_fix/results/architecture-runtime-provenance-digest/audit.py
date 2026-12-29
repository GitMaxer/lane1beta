import json,sys
from pathlib import Path
W=Path(sys.argv[1]);n={r:list(map(json.loads,open(W/f'2311-{r}-main.jsonl')))for r in ('a','b')};assert all(z[-1]['status']=='complete' for z in n.values());assert n['a'][0]['cases']==n['b'][0]['cases']
comparison={}
for label in ('initial','after_train'):
 a,b=[next(z for z in rr if z['stage']=='digest_receipt'and z['label']==label)for rr in n.values()];assert all(x['detached_reverse_verified']and x['live_raw_unchanged']for x in (a,b));assert a['provenance_pairs']==b['provenance_pairs']
 comparison[label]={'raw_equal':a['raw']==b['raw'],'canonical_equal':a['canonical_timestamp_only']==b['canonical_timestamp_only'],'observed_at_equal':a['observed_at']==b['observed_at'],'record_count':len(a['observed_at']),'raw_different_core_fields':[k for k in a['raw_core_fields']if a['raw_core_fields'][k]!=b['raw_core_fields'][k]],'canonical_different_core_fields':[k for k in a['canonical_core_fields']if a['canonical_core_fields'][k]!=b['canonical_core_fields'][k]],'canonical_different_root_fields':[k for k in a['canonical_root_fields']if a['canonical_root_fields'][k]!=b['canonical_root_fields'][k]],'W_exact':a['W']==b['W'],'bank_exact':a['bank']==b['bank'],'clock_exact':a['clock']==b['clock']}
fr={r:[z['row']for z in rr if z['stage']=='free']for r,rr in n.items()};assert len(fr['a'])==len(fr['b'])==4;out={}
for r,rr in n.items():
 t=next(z for z in rr if z['stage']=='train');out[f'2311-{r}']={'free':4,'eval_ticks':sum(z['physical_ticks']for z in fr[r]),'train_ticks':t['ticks'],'updates':t['updates'],'cross_acquisition_comparison':comparison,'raw_free_exact':sum(a==b for a,b in zip(fr['a'],fr['b'])),'decision_exact':sum(a['decision_ids']==b['decision_ids']for a,b in zip(fr['a'],fr['b'])),'guard':(W/f'2311-{r}-guard.log').read_text()}
print(json.dumps(out,indent=2))
