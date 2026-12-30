"""Diagnostic only; preserve strict native CE SHA audit. No training."""
import argparse,base64,hashlib,json,os
from pathlib import Path
import numpy as np
import torch
p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--baseline',type=Path);p.add_argument('--arrays',required=True,type=Path);a=p.parse_args()
torch.set_num_threads(1)
last=None;rows=[];vectors=[];h=hashlib.sha256()
with a.raw.open('rb')as f:
    for l in f:
        h.update(l);r=json.loads(l)
        if r['stage']=='relation_token_result':last=r
        elif r['stage']=='margin_guard':
            b=base64.b64decode(last['score_f32_b64'],validate=True)
            assert hashlib.sha256(b).hexdigest()==last['score_f32_sha256']
            x=torch.from_numpy(np.frombuffer(b,dtype='<f4').copy());e=-torch.softmax(x,dim=0);e[r['target']]+=1.
            h2=hashlib.sha256(e.numpy().tobytes()).hexdigest()
            rows.append(dict(lesson=r['lesson_id'],role=r['role'],actual_error_sha=r['native_error_sha'],reconstructed_sha=h2,exact=h2==r['native_error_sha']))
            vectors.append(e.numpy().copy())
v=np.stack(vectors);np.save(a.arrays,v)
out=dict(raw_sha256=h.hexdigest(),torch=torch.__version__,numpy=np.__version__,cpu_capability=torch.backends.cpu.get_cpu_capability(),environment_capability=os.environ.get('ATEN_CPU_CAPABILITY'),threads=torch.get_num_threads(),events=len(rows),exact=sum(r['exact']for r in rows),rows=rows)
if a.baseline:
    ref=np.load(a.baseline);assert ref.shape==v.shape
    d=np.abs(ref.astype(np.float64)-v.astype(np.float64));out.update(max_abs_difference=float(d.max()),different_values=int(np.count_nonzero(d)),total_values=int(d.size))
with a.out.open('x')as f:json.dump(out,f,sort_keys=True,indent=2);f.write('\n')
print({k:v for k,v in out.items()if k!='rows'})
