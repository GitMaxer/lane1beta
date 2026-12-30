import json,time,sys,statistics
from pathlib import Path
import numpy as np
from hmce_identity_factor import OpaqueIdentityFactor,ib
from test_hmce_identity_factor import witness

def run(seed):
 t=time.perf_counter();b=ib.IdentityBinding(namespace='Lane-HMCE-HDC-'+str(seed));a=OpaqueIdentityFactor(b,seed,516);rows=[];alias=collisions=negative=stale=unrelated=0;vectors=[]
 for i in range(128):
  tag=f'T{i}';literal=f'Name{i//2}';o,p=witness(b,f's{i}',0,tag,literal,group=f'g{i}');q,r=witness(b,f'a{i}',0,tag,f'Alias{i}Ω','receiver',group=f'h{i}')
  if i==0:a.set_reference(o,p)
  v=a.issue(o,p);w=a.issue(q,r);assert a.current(v,o,p)and a.current(w,q,r);alias+=int(v.values==w.values);vectors.append(v.vector().copy());rows.append((o,p,v,q,r,w))
 for i in range(0,128,2):
  collisions+=int(rows[i][2].values==rows[i+1][2].values);z=b.candidates(f'Name{i//2}');assert z.status=='ambiguous'and z.authorized_digest is None;negative+=1
 for i in range(64):
  o,p,v,q,r,w=rows[i]
  if i%2==0:b.revoke(f's{i}',p)
  else:witness(b,f's{i}',1,f'new{i}',f'Name{i//2}',group=f'g{i}',prior=0)
  stale+=int(not a.current(v,o,p));unrelated+=int(a.current(w,q,r));assert not a.current(v,o,p)and a.current(w,q,r)
 x=np.stack(vectors).astype(np.int32);sim=x@x.T/516.;i,j=np.triu_indices(128,1);pairs=np.abs(sim[i,j]);return dict(seed=seed,claims=256,alias_exact=alias,homonym_collisions=collisions,homonym_pairs=64,literal_only_denials=negative,stale_refusals=stale,alias_survives=unrelated,mean_abs_cross=float(pairs.mean()),max_abs_cross=float(pairs.max()),seconds=time.perf_counter()-t)
if __name__=='__main__':
 out=Path(sys.argv[1]);out.write_text(json.dumps(dict(status='complete',rows=[run(s)for s in(9131,9133,9137,9139)]),indent=2)+'\n')
