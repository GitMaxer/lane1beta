import json,sys,hashlib
from pathlib import Path
import numpy as np
import torch
import panel as rp
from native_flat_scope import require,t_sha
from native_context_map import atom,CODE_SEED
from native_identity_map import ANCHOR
from relation_acquisition import A,AH,B,BH

def vector(row):
 if not row.get('eventful')or 'feature'not in row:return None
 t=torch.tensor(row['feature'],dtype=torch.float32);require(t_sha(t)==row['feature_sha']and t.numel()==516,'actual feature receipt SHA');v=t.numpy().astype(np.float64);n=np.linalg.norm(v)
 return v/n if n>0 else None

def subspace(v):
 x=np.stack(v);_,s,vt=np.linalg.svd(x,full_matrices=False);rank=int((s>1e-8*s[0]).sum());return vt[:rank],rank,s.tolist()

def stats(z,q,v):
 proj=(q@z);free=max(0.,1.-float(proj@proj));return dict(free=free,max_abs_cos=float(np.max(np.abs(v@z))),mean_abs_cos=float(np.mean(np.abs(v@z))))

def run(path):
 x=json.loads(path.read_bytes());a=x['arms']['typed'];e=a['evaluations'];require('A6'in e and 'B3'in e,'actual finished A/B evaluations');panel={q.source_id:q for q in rp.source_panel()};protected=[];ctx=[];src=[]
 for sid in A:
  r=e['A6'][sid]
  if not r['correct']:continue
  for row in r['rows']:
   v=vector(row)
   if v is not None:protected.append(v);ctx.append(panel[sid].context.literal);src.append(sid)
 require(len(protected)>0,'old correct native A witness');v=np.stack(protected);q,rank,s=subspace(protected);by={}
 for c in set(ctx):
  z=[r for r,k in zip(protected,ctx)if k==c];qq,rr,ss=subspace(z);by[c]=(np.stack(z),qq,rr)
 rows=[]
 for phase in('A6','B1','B3'):
  for sid in (*A,*AH,*B,*BH):
   r=e[phase][sid];z=vector(r['rows'][0])if r['rows']else None
   if z is None:continue
   source=panel[sid];identity=source.cue.literal;c=source.context.literal
   for seed in(CODE_SEED,90801,90803,90807,90809):
    # native_context_map.atom fixes CODE_SEED; independent sensitivity follows the same domain-separated algorithm.
    def explicit_atom(seed,domain,literal):
     h=hashlib.sha256(json.dumps([seed,516,domain,literal],ensure_ascii=False,separators=(',',':')).encode()).digest();g=np.random.default_rng(int.from_bytes(h[:16],'little'));return (g.integers(0,2,516,dtype=np.int8)*2-1).astype(np.float64)
    factor=explicit_atom(seed,'source-cue-identity',identity)*explicit_atom(seed,'source-cue-identity',ANCHOR)
    if seed==CODE_SEED:require(np.array_equal(factor,(atom(516,'source-cue-identity',identity)*atom(516,'source-cue-identity',ANCHOR)).numpy()),'frozen HDC22 identity code parity')
    for mode,t in(('context_only',z),('identity_factor',z*factor)):
     all_stats=stats(t,q,v);cv,cq,cr=by[c];same=stats(t,cq,cv);rows.append(dict(phase=phase,sid=sid,source_identity=identity,context=c,seed=seed,mode=mode,split='held'if sid in AH+BH else'train',all=all_stats,same_context=same,feature_sha=r['rows'][0]['feature_sha']))
 receipt=hashlib.sha256(json.dumps({k:e[k]for k in('A6','B1','B3')},sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
 return dict(seed=x['seed'],source_eval_sha=receipt,protected_sources=src,rank=rank,singular_values=s,rows=rows)
if __name__=='__main__':
 out=Path(sys.argv[1]);r=run(Path(sys.argv[2]));out.write_text(json.dumps(dict(status='complete',**r),indent=2)+'\n')
