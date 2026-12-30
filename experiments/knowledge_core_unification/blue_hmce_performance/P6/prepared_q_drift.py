"""Independent actual train prepared-vs-memory q numerical drift; no owner import."""
import argparse,base64,collections,hashlib,json,math
from pathlib import Path
import numpy as np

def unpack(x):
 b=base64.b64decode(x['b64'],validate=True)
 if hashlib.sha256(b).hexdigest()!=x['sha256']:raise ValueError('actual native q SHA')
 a=np.frombuffer(b,dtype=np.dtype(x['dtype']));
 if tuple(x['shape'])!=(64,)or a.shape!=(64,)or not np.isfinite(a).all():raise ValueError('actual native q 64D')
 return a.astype(np.float64)
def audit(path,limit=None):
 size=path.stat().st_size if limit is None else limit;used=0;h=hashlib.sha256();preps={};pairs=collections.defaultdict(list);complete=set()
 with path.open('rb')as f:
  while used<size:
   line=f.readline(size-used)
   if not line.endswith(b'\n'):break
   used+=len(line);h.update(line);r=json.loads(line);st=r['stage']
   if st=='train_query':preps[(r['arm'],r['wave'],r['lesson'],r['key'])]=r['q']
   elif st=='ca3_write':
    k=(r['arm'],r['wave'],r['lesson'],r['key']);x=preps[k];y=r['q'];a,b=unpack(x),unpack(y);na=np.linalg.norm(a);nb=np.linalg.norm(b);e=a-b
    pairs[r['arm']].append(dict(wave=r['wave'],lesson=r['lesson'],key=r['key'],prepared_sha=x['sha256'],actual_writer_sha=y['sha256'],same_bytes=x['sha256']==y['sha256'],l2=float(np.linalg.norm(e)),max_abs=float(np.max(abs(e))),cos=float(a@b/(na*nb)),prepared_norm=float(na),actual_writer_norm=float(nb)))
   elif st=='arm_restored':complete.add(r['arm'])
 out={}
 for arm,rs in pairs.items():
  if arm not in complete:continue
  z=[r for r in rs if not r['same_bytes']];out[arm]=dict(n=len(rs),exact_bytes=len(rs)-len(z),different_bytes=len(z),max_l2=max(r['l2']for r in rs),max_abs=max(r['max_abs']for r in rs),differences=z)
 return dict(scope='actual prepared q vs actual native CA3 writer q, may differ due downstream memory query; no reconstruction of mechanism from norm alone',exact_prefix_bytes=used,raw_prefix_sha256=h.hexdigest(),complete_arms=sorted(complete),results=out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--prefix-bytes',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(audit(a.input,a.prefix_bytes),indent=2,allow_nan=False)+'\n')
