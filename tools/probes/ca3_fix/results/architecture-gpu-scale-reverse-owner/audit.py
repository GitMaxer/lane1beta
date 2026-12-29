"""Native reverse crossover with historical independent GPU acquisition comparator."""
import json,gzip,hashlib
from pathlib import Path
p=Path(__file__).parent;r=json.load(open(p/'report.json'));data=(p/'role-gpu-parity.jsonl.gz').read_bytes();assert hashlib.sha256(data).hexdigest()==r['experiment']['sha256']
assert r['cleanup']=='deleted' and r['active_runtimes_after_cleanup']==0 and r['complete_transfer']
x=list(map(json.loads,gzip.decompress(data).decode().splitlines()));h=list(map(json.loads,gzip.open(p.parent/'architecture-gpu-native-scale/role-gpu-parity.jsonl.gz','rt')))
assert x[0]['runtime']==h[0]['runtime'] and x[0]['geometry']==h[0]['geometry']==[8,512] and x[0]['cases']==h[0]['cases']
assert next(z for z in x if z['stage']=='initial_move')['before']==next(z for z in h if z['stage']=='initial_move')['before']
tr=[z for z in x if z['stage']=='train'];ht=[z for z in h if z['stage']=='train'];assert all(a['schedule']==b['schedule']for a,b in zip(tr,ht))
rows={dev:[z['row']for z in x if z['stage']=='free' and z['device']==dev]for dev in ('cuda_acquired','cpu_gpu_acquired','cuda_return')};hr=[z['row']for z in h if z['stage']=='free']
assert all(z['owner_exact']for z in x if z['stage']=='panel')
for m in x:
 if m['stage']in ('reverse_move','return_move'):assert m['exact_weights'] and m['before']==m['after']
def compare(a,b):
 return [{'case':x['case_id'],'same_case':x['case_id']==y['case_id'],'same_decisions':x['decision_ids']==y['decision_ids'],'same_ticks':x['physical_ticks']==y['physical_ticks'],'same_raw':x['full_rank']==y['full_rank'],'ranks':[[r['rank'],s['rank']]for r,s in zip(x['full_rank'],y['full_rank'])],'feature_exact':[r['feature_sha256']==s['feature_sha256']for r,s in zip(x['full_rank'],y['full_rank'])],'exact':[x['exact_eos'],y['exact_eos']]}for x,y in zip(a,b)]
comparisons={'historical_gpu':compare(hr,rows['cuda_acquired']),'reverse_gpu_cpu':compare(rows['cuda_acquired'],rows['cpu_gpu_acquired']),'roundtrip':compare(rows['cuda_acquired'],rows['cuda_return'])};assert all(z['same_case']for zz in comparisons.values()for z in zz)
print(json.dumps({'cpu_free':len(rows['cpu_gpu_acquired']),'gpu_free':len(rows['cuda_acquired'])+len(rows['cuda_return']),'eval_ticks':sum(z['physical_ticks']for rr in rows.values()for z in rr),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(z['updates']for z in tr),'partial_ticks':sum(z['physical_ticks_completed']for z in x if z['stage']=='train_failure'),'train_parity':[{'wave':a['wave'],'weights_exact':a['weights']==b['weights'],'updates_exact':a['updates']==b['updates']}for a,b in zip(tr,ht)],'panels':[z for z in x if z['stage']=='panel'],'comparisons':comparisons,'summary':x[-1],'guard':r['experiment']['guard'],'exit_code':r['experiment']['exit_code'],'cleanup':r['cleanup']},indent=2))
