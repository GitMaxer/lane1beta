import json,gzip,hashlib
from pathlib import Path
p=Path(__file__).parent
r=json.load(open(p/'report.json'));data=(p/'role-gpu-parity.jsonl.gz').read_bytes()
assert hashlib.sha256(data).hexdigest()==r['experiment']['sha256']
assert r['cleanup']=='deleted'and r['active_runtimes_after_cleanup']==0 and r['complete_transfer']and r['experiment']['exit_code']==0 and not r['experiment']['guard']
x=[json.loads(l)for l in gzip.decompress(data).decode().splitlines()]
assert x[0]['runtime']=='c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a'
cpu,p_cpu,gpu=([z['row']for z in x if z['stage']=='free'and z['device']==dev]for dev in ('cpu','cpu_all','cuda_all'))
assert len(cpu)==len(p_cpu)==len(gpu)==4 and all(z['owner_exact']for z in x if z['stage']=='panel')
assert all(a['decision_ids']==b['decision_ids']and a['full_rank']==b['full_rank']and a['physical_ticks']==b['physical_ticks']for a,b in zip(cpu,p_cpu))
fail=[z for z in x if z['stage']=='failure'];assert len(fail)==1 and fail[0]['device']=='cuda_ca3_phase'and 'route_pole_to_sub_bank' in fail[0]['traceback']and 'torch.dot(pole, d["pole"])'in fail[0]['traceback']
assert any(z['stage']=='uninstrumented_retry'and not z['passed']and z['device']=='cuda_ca3_phase'for z in x)
dev=next(z for z in x if z['stage']=='router_devices');assert dev['stored_pole_devices']==['cuda:0'] and dev['domains']==8
assert next(z for z in x if z['stage']=='move')['exact_weights']
pairs=[]
for a,b in zip(cpu,gpu):
 assert a['case_id']==b['case_id']
 pairs.append({'case':a['case_id'],'exact_cpu':a['exact_eos'],'exact_gpu':b['exact_eos'],'same_decisions':a['decision_ids']==b['decision_ids'],'ticks':[a['physical_ticks'],b['physical_ticks']],
  'ranks':[[p['rank'],q['rank']]for p,q in zip(a['full_rank'],b['full_rank'])],'feature_exact':[p['feature_sha256']==q['feature_sha256']for p,q in zip(a['full_rank'],b['full_rank'])],
  'margins':[[p['margin'],q['margin']]for p,q in zip(a['full_rank'],b['full_rank'])]})
tr=[z for z in x if z['stage']=='train']
print(json.dumps({'cpu_free':len(cpu)+len(p_cpu),'gpu_free':len(gpu),'eval_ticks':sum(z['physical_ticks']for z in cpu+p_cpu+gpu),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(z['updates']for z in tr),'cpu_noop':4,'pairs':pairs,'gpu_summary':next(z for z in x if z['stage']=='gpu_summary'),'cleanup':r['cleanup']},indent=2))
