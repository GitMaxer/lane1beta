"""Audit actual full-vocab native CPU/T4 panels, distinguish incomplete GPU."""
import json,gzip,hashlib
from pathlib import Path
p=Path(__file__).parent
r=json.load(open(p/'report.json'));data=(p/'role-gpu-parity.jsonl.gz').read_bytes()
assert hashlib.sha256(data).hexdigest()==r['experiment']['sha256']
assert r['cleanup']=='deleted'and r['active_runtimes_after_cleanup']==0 and r['complete_transfer']
x=[json.loads(l)for l in gzip.decompress(data).decode().splitlines()]
assert x[0]['runtime']=='c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a'
assert x[0]['geometry']==[8,512]
hist=[json.loads(l)for l in gzip.open(p.parent/'architecture-gpu-native-scale/cpu-main.jsonl.gz','rt')]
assert x[0]['cases']==hist[0]['cases'] and next(z for z in x if z['stage']=='initial_weights')['weights']==next(z for z in hist if z['stage']=='initial_weights')['weights']
cpu,p_cpu,gpu=([z['row']for z in x if z['stage']=='free'and z['device']==dev]for dev in ('cpu','cpu_all','cuda_all'))
assert all(z['owner_exact']for z in x if z['stage']=='panel')
parity=sum(a['decision_ids']==b['decision_ids']and a['full_rank']==b['full_rank']and a['physical_ticks']==b['physical_ticks']for a,b in zip(cpu,p_cpu))
if len(cpu)==len(p_cpu)==16:assert parity==16
pairs=[]
for a,b in zip(cpu,gpu):
 assert a['case_id']==b['case_id']
 pairs.append({'case':a['case_id'],'exact_cpu':a['exact_eos'],'exact_gpu':b['exact_eos'],'available_cpu':a['full_rank'][0]['eventful'],'available_gpu':b['full_rank'][0]['eventful'],'same_decisions':a['decision_ids']==b['decision_ids'],'ticks':[a['physical_ticks'],b['physical_ticks']],
  'ranks':[[p['rank'],q['rank']]for p,q in zip(a['full_rank'],b['full_rank'])],'feature_exact':[p['feature_sha256']==q['feature_sha256']for p,q in zip(a['full_rank'],b['full_rank'])],
  'margins':[[p['margin'],q['margin']]for p,q in zip(a['full_rank'],b['full_rank'])]})
tr=[z for z in x if z['stage']=='train']
htr=[z for z in hist if z['stage']=='train'];hfr=[z['row']for z in hist if z['stage']=='free']
assert all(a['schedule']==b['schedule'] and a['ticks']==b['ticks']for a,b in zip(tr,htr))
build_train=[{'wave':a['wave'],'W_exact':a['weights']['W']==b['weights']['W'],'dense_exact':a['weights']['dense']==b['weights']['dense'],'same_updates':a['updates']==b['updates']}for a,b in zip(tr,htr)]
build_panel=[{'case':a['case_id'],'same_decisions':a['decision_ids']==b['decision_ids'],'same_rank':a['full_rank']==b['full_rank'],'cpu_exact':a['exact_eos'],'local_exact':b['exact_eos']}for a,b in zip(cpu,hfr)]
print(json.dumps({'cpu_free':len(cpu)+len(p_cpu),'gpu_free':len(gpu),'eval_ticks':sum(z['physical_ticks']for z in cpu+p_cpu+gpu),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(z['updates']for z in tr),'cpu_noop':parity,'build_train':build_train,'build_panel':build_panel,'pairs':pairs,'gpu_summary':next((z for z in x if z['stage']=='gpu_summary'),None),'failures':[z for z in x if z['stage']=='failure'],'cleanup':r['cleanup'],'guard':r['experiment']['guard'],'exit_code':r['experiment']['exit_code']},indent=2))
