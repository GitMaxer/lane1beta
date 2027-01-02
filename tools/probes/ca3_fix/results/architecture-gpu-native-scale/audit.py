"""Actual matched-scale CPU/GPU native acquisition; incomplete separately."""
import json,gzip,hashlib
from pathlib import Path
p=Path(__file__).parent
cpu=[json.loads(l)for l in gzip.open(p/'cpu-main.jsonl.gz','rt')]
r=json.load(open(p/'report.json'));data=(p/'role-gpu-parity.jsonl.gz').read_bytes()
assert hashlib.sha256(data).hexdigest()==r['experiment']['sha256']
assert r['cleanup']=='deleted' and r['active_runtimes_after_cleanup']==0 and r['complete_transfer']
gpu=[json.loads(l)for l in gzip.decompress(data).decode().splitlines()]
assert cpu[0]['runtime']==gpu[0]['runtime']=='c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a'
assert cpu[0]['geometry']==gpu[0]['geometry']==[8,512] and cpu[0]['cases']==gpu[0]['cases']
assert next(z for z in cpu if z['stage']=='initial_weights')['weights']==next(z for z in gpu if z['stage']=='initial_move')['before']
ct=[z for z in cpu if z['stage']=='train'];gt=[z for z in gpu if z['stage']=='train']
cf=[z['row']for z in cpu if z['stage']=='free'];gf=[z['row']for z in gpu if z['stage']=='free']
assert all(a['schedule']==b['schedule']for a,b in zip(ct,gt))
pairs=[]
for a,b in zip(cf,gf):
 assert a['case_id']==b['case_id']
 pairs.append({'case':a['case_id'],'cpu_exact':a['exact_eos'],'gpu_exact':b['exact_eos'],'cpu_available':a['full_rank'][0]['eventful'],'gpu_available':b['full_rank'][0]['eventful'],'same_decisions':a['decision_ids']==b['decision_ids'],'same_ticks':a['physical_ticks']==b['physical_ticks'],'ranks':[[p['rank'],q['rank']]for p,q in zip(a['full_rank'],b['full_rank'])],'feature_exact':[p['feature_sha256']==q['feature_sha256']for p,q in zip(a['full_rank'],b['full_rank'])]})
waves=[{'wave':a['wave'],'W_exact':a['weights']['W']==b['weights']['W'],'dense_exact':a['weights']['dense']==b['weights']['dense'],'sparse_exact':a['weights']['sparse']==b['weights']['sparse'],'clock_exact':a['weights']['clock']==b['weights']['clock'],'same_updates':a['updates']==b['updates']}for a,b in zip(ct,gt)]
print(json.dumps({'cpu_free':len(cf),'gpu_free':len(gf),'eval_ticks':sum(z['physical_ticks']for z in cf+gf),'train_ticks':sum(z['ticks']for z in ct+gt),'updates':sum(z['updates']for z in ct+gt),'partial_ticks':sum(z['physical_ticks_completed']for z in cpu+gpu if z['stage']=='train_failure'),'waves':waves,'pairs':pairs,'cpu_summary':cpu[-1],'gpu_summary':gpu[-1],'cpu_failures':[z for z in cpu if z['stage']=='train_failure'],'gpu_failures':[z for z in gpu if z['stage']=='train_failure'],'cleanup':r['cleanup']},indent=2))
