"""P388 detached exact state change audit of self-generated owner states.
No physical execution or causal claim. Compare complete common runtime tensor
paths, especially neural membrane/refractory/chemistry versus W/mesh weights.
"""
import argparse,json,math
from pathlib import Path
from .staged_pa import file_sha,CHECKPOINTS
RAW_FINAL='4a9ac6b671b36a28de8c7fad310bef239ea54aba23f66f96316bf62568ad82d4'
def main():
 import torch,numpy as np
 p=argparse.ArgumentParser();p.add_argument('--before',type=Path,required=True);p.add_argument('--after',type=Path,required=True);p.add_argument('--out',type=Path,required=True);q=p.parse_args();assert file_sha(q.before)==CHECKPOINTS[11867] and file_sha(q.after)==RAW_FINAL
 torch.set_num_threads(1);a=torch.load(q.before,map_location='cpu',weights_only=False)['state'];b=torch.load(q.after,map_location='cpu',weights_only=False)['payload']['state'];paths=[];missing=[];scalars=[];summary={}
 def visit(x,y,path):
  group='.'.join(path[:2]);s=summary.setdefault(group,dict(equal_tensors=0,changed_tensors=0,equal_scalars=0,changed_scalars=0))
  if isinstance(x,torch.Tensor):
   if not isinstance(y,torch.Tensor)or x.shape!=y.shape or x.dtype!=y.dtype:missing.append(dict(path='.'.join(path),kind='shape_or_dtype'));return
   # Byte equality, including FP signed zero and NaN payload.
   exact=torch.equal(x.contiguous().reshape(-1).view(torch.uint8),y.contiguous().reshape(-1).view(torch.uint8));s['equal_tensors' if exact else 'changed_tensors']+=1
   if not exact:
    x0=x.detach().to(torch.float64);y0=y.detach().to(torch.float64);finite=bool(torch.isfinite(x0).all()and torch.isfinite(y0).all());d=y0-x0
    paths.append(dict(path='.'.join(path),shape=list(x.shape),dtype=str(x.dtype),elements=x.numel(),finite=finite,l2=float(d.norm())if finite else None,max_abs=float(d.abs().max())if finite and d.numel()else None,before_mean=float(x0.mean())if finite and x.numel()else None,after_mean=float(y0.mean())if finite and y.numel()else None))
  elif isinstance(x,dict)and isinstance(y,dict):
   for k in sorted(x.keys()|y.keys(),key=str):
    if k not in x or k not in y:missing.append(dict(path='.'.join(path+[str(k)]),kind='key_added_or_removed'));continue
    visit(x[k],y[k],path+[str(k)])
  elif isinstance(x,(tuple,list))and isinstance(y,(tuple,list)):
   for i,(u,v)in enumerate(zip(x,y)):visit(u,v,path+[str(i)])
   if len(x)!=len(y):missing.append(dict(path='.'.join(path),kind='sequence_length',before=len(x),after=len(y)))
  elif type(x)in (bool,int,float,str,type(None))and type(y)in (bool,int,float,str,type(None)):
   eq=type(x)==type(y)and x==y;s['equal_scalars' if eq else 'changed_scalars']+=1
   if not eq and type(x)in (bool,int,float)and type(y)in (bool,int,float) and all(math.isfinite(float(z))for z in (x,y)):scalars.append(dict(path='.'.join(path),before=x,after=y))
 visit(a,b,[])
 # Report only numeric state telemetry and tensor metrics: no private text or
 # raw weights. Stable weight family classification by exact path names.
 q.out.write_text(json.dumps(dict(scope='detached state comparison; not causal intervention',physical_ticks=0,summary=summary,changed_numeric_scalars=scalars,changed_tensors=paths,missing=missing),indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
