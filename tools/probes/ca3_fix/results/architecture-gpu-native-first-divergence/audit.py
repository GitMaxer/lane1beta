import json,gzip,hashlib
from pathlib import Path
p=Path(__file__).parent;r=json.load(open(p/'report.json'));data=(p/'role-gpu-parity.jsonl.gz').read_bytes();assert hashlib.sha256(data).hexdigest()==r['experiment']['sha256'] and r['cleanup']=='deleted' and r['active_runtimes_after_cleanup']==0
n=list(map(json.loads,gzip.decompress(data).decode().splitlines()));a={d:[z for z in n if z['device']==d]for d in ('cpu','cuda')}
assert a['cpu'][0]['runtime']==a['cuda'][0]['runtime'] and a['cpu'][0]['torch']==a['cuda'][0]['torch'] and a['cpu'][0]['geometry']==a['cuda'][0]['geometry']==[8,512] and a['cpu'][0]['cases']==a['cuda'][0]['cases']
assert next(z for z in a['cpu']if z['stage']=='initial_move')['before']==next(z for z in a['cuda']if z['stage']=='initial_move')['before']
t={d:[z for z in rr if z['stage']=='train']for d,rr in a.items()};assert all(x['schedule']==y['schedule']for x,y in zip(t['cpu'],t['cuda']))
l={d:{z['learn_i']:z for z in rr if z['stage']=='learn'}for d,rr in a.items()};w={d:{z['learn_i']:z for z in rr if z['stage']=='projector'}for d,rr in a.items()}
comparisons=[]
for i in sorted(set(l['cpu'])&set(l['cuda'])):
 x,y=l['cpu'][i],l['cuda'][i];assert x['target']==y['target']
 row={'learn_i':i,'wave':x['wave'],'target':x['target'],'frames_exact':x['frames']==y['frames'],'same_update':x['updated']==y['updated'],'same_teacher_winner':x['predicted_before_update']==y['predicted_before_update'],'projector_both':i in w['cpu'] and i in w['cuda']}
 if row['projector_both']:
  x,y=w['cpu'][i],w['cuda'][i];row.update(W_before_exact=x['W_before']==y['W_before'],W_after_exact=x['W_after']==y['W_after'],feature_exact=x['feature_sha']==y['feature_sha'],error_exact=x['error_sha']==y['error_sha'],max_feature_delta=max(abs(a-b)for a,b in zip(x['feature'],y['feature']))if x['feature']is not None and y['feature']is not None else None,gain_same=x['gain']==y['gain'],optimizer_same=x['optimizer']==y['optimizer'])
 comparisons.append(row)
print(json.dumps({'cpu_free':0,'gpu_free':0,'eval_ticks':0,'train_ticks':sum(z['ticks']for rr in t.values()for z in rr),'updates':sum(z['updates']for rr in t.values()for z in rr),'partial_ticks':sum(z['physical_ticks_completed']for z in n if z['stage']=='train_failure'),'completed':{d:[z for z in rr if z['stage']=='summary']for d,rr in a.items()},'native_learn_calls':{d:len(rr)for d,rr in l.items()},'projector_calls':{d:len(rr)for d,rr in w.items()},'comparisons':comparisons,'cleanup':r['cleanup'],'guard':r['experiment']['guard'],'exit_code':r['experiment']['exit_code']},indent=2))
