import json,gzip,hashlib
from pathlib import Path
p=Path(__file__).parent
r=json.load(open(p/'report.json'));data=(p/'role-gpu-parity.jsonl.gz').read_bytes()
assert hashlib.sha256(data).hexdigest()==r['experiment']['sha256']
assert r['cleanup']=='deleted' and r['active_runtimes_after_cleanup']==0 and r['complete_transfer']
x=[json.loads(l)for l in gzip.decompress(data).decode().splitlines()]
assert x[0]['runtime']=='c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a'
assert next(z for z in x if z['stage']=='initial_move')['exact_weights']
t=[z for z in x if z['stage']=='train'];f=[z for z in x if z['stage']=='train_failure'];rows=[z['row']for z in x if z['stage']=='free']
assert len(t)==1 and t[0]['ticks']==120 and t[0]['updates']==24 and len(f)==1 and f[0]['wave']==2 and f[0]['physical_ticks_completed']==0 and not rows
assert 'line 41, in clean_up_stimulus_in_ca3_attractor' in f[0]['traceback']
print(json.dumps({'cpu_free':0,'gpu_free':len(rows),'eval_ticks':0,'train_ticks':sum(z['ticks']for z in t),'updates':sum(z['updates']for z in t),'partial_ticks':sum(z['physical_ticks_completed']for z in f),'train':t,'failures':f,'summary':x[-1],'cleanup':r['cleanup']},indent=2))
