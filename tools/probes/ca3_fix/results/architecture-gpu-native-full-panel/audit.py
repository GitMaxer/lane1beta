import json,gzip,hashlib
from pathlib import Path
p=Path(__file__).parent
r=json.load(open(p/'report.json'));data=(p/'role-gpu-parity.jsonl.gz').read_bytes()
assert hashlib.sha256(data).hexdigest()==r['experiment']['sha256']
assert r['cleanup']=='deleted' and r['active_runtimes_after_cleanup']==0 and r['complete_transfer'] and r['experiment']['exit_code']==0 and not r['experiment']['guard']
x=[json.loads(l)for l in gzip.decompress(data).decode().splitlines()]
assert x[0]['runtime']=='c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a'
assert next(z for z in x if z['stage']=='initial_move')['exact_weights']
t=[z for z in x if z['stage']=='train'];rows=[z['row']for z in x if z['stage']=='free'];assert len(t)==3 and len(rows)==16 and all(z['owner_exact']for z in x if z['stage']=='panel')
dev=next(z for z in x if z['stage']=='post_imprint_devices');fix=next(z for z in x if z['stage']=='salience_boundary')
assert dev['devices']['w_ca3_salience']=='cpu' and dev['devices']['w_ca3_attractors']=='cuda:0' and fix['applied'] and fix['exact_hashes'] and fix['devices_after']['w_ca3_salience']=='cuda:0'
old=[json.loads(l)for l in gzip.open(p.parent/'architecture-gpu-router-full-panel/role-gpu-parity.jsonl.gz','rt')]
ct=[z for z in old if z['stage']=='train'];cf=[z['row']for z in old if z['stage']=='free'and z['device']=='cpu']
waves=[{'wave':a['wave'],'same_updates':a['updates']==b['updates'],'W_exact':a['weights']['W']==b['weights']['W'],'dense_exact':a['weights']['dense']==b['weights']['dense'],'sparse_exact':a['weights']['sparse']==b['weights']['sparse'],'clock_exact':a['weights']['clock']==b['weights']['clock']}for a,b in zip(ct,t)]
pairs=[{'case':a['case_id'],'same_decisions':a['decision_ids']==b['decision_ids'],'same_ticks':a['physical_ticks']==b['physical_ticks'],'cpu_exact':a['exact_eos'],'gpu_exact':b['exact_eos'],'margins':[[p['margin'],q['margin']]for p,q in zip(a['full_rank'],b['full_rank'])],'ranks':[[p['rank'],q['rank']]for p,q in zip(a['full_rank'],b['full_rank'])],'feature_exact':[p['feature_sha256']==q['feature_sha256']for p,q in zip(a['full_rank'],b['full_rank'])]}for a,b in zip(cf,rows)]
print(json.dumps({'cpu_free':0,'gpu_free':len(rows),'eval_ticks':sum(z['physical_ticks']for z in rows),'train_ticks':sum(z['ticks']for z in t),'updates':sum(z['updates']for z in t),'device_receipt':dev,'fix':fix,'train_compare_cpu':waves,'pairs':pairs,'gpu_summary':x[-1],'cleanup':r['cleanup']},indent=2))
