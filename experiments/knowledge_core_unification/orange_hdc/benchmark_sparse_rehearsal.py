import sys,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from sparse_rehearsal import Candidate,choose

def archive(p):
 raw=p.read_bytes();r=json.loads(raw);assert r['status']=='complete';a=r['arms']['typed_sign'];rows=[];sources=[];latest={}
 for l in a['lessons']:
  loc=[c['local']for c in l['credit']if c.get('local')is not None]
  if len(loc)==2:latest[l['sid']]=loc
 for sid in r['A']+r['B']:
  ls=latest[sid];sources.append(sid)
  for l in ls:
   x=np.asarray(l['feature'],dtype=np.float32);assert data_sha256(torch.from_numpy(x))==l['feature_sha'];rows.append((x.astype(np.float64),l['target_col']))
 return hashlib.sha256(raw).hexdigest(),sources,rows

def run(seed,probes,k,sha,sources,rows):
 rng=np.random.default_rng(seed+probes+k);v=50257;X=np.stack([x for x,y in rows]);y=np.array([y for x,y in rows]);X=np.concatenate([X]+[X+rng.normal(0,.01,X.shape)for _ in range(probes//len(X)-1)]);y=np.tile(y,probes//len(rows));assert len(X)==probes
 # Synthetic W and synthetic sparse candidate deltas along actual local feature directions.
 W=rng.normal(0,.05,(X.shape[1],v));S=X@W;del W;sourceids={s:hashlib.sha256((sha+s).encode()).hexdigest()for s in sources};cs=[];short=np.unique(y)
 for i,sid in enumerate(sources):
  c=np.unique(np.r_[short,rng.choice(v,k-len(short),replace=False)]);d=X@np.stack([rows[2*i][0],rows[2*i+1][0]],axis=1)@rng.normal(0,.03,(2,len(c)));cs.append(Candidate(sid,int(sid.split('-')[1]),sourceids[sid],c,d))
 out={};lens=[]
 for mode in('dense','sparse','shortlist'):
  times=[];result=None
  for _ in range(2):
   t=time.perf_counter();q=choose(S,y,cs,sourceids,mode=mode,shortlist=short);times.append(time.perf_counter()-t)
   if result is not None:assert result==q
   result=q
  out[mode]=dict(s=times,result=result)
 assert out['dense']['result']==out['sparse']['result'];return dict(seed=seed,probes=probes,k=k,source_sha=sha,v=v,score_bytes=S.nbytes,delta_bytes=sum(c.delta.nbytes for c in cs),**out)
if __name__=='__main__':
 p=Path(sys.argv[1]);sha,src,rows=archive(Path(sys.argv[2]));out=[]
 for seed in(9421,9423,9427,9429):
  for n in(16,64):
   for k in(16,128,512):
    out.append(run(seed,n,k,sha,src,rows));print(seed,n,k,flush=True);p.write_text(json.dumps(dict(status='in_progress',rows=out),indent=2)+'\n')
 p.write_text(json.dumps(dict(status='complete',rows=out),indent=2)+'\n')
