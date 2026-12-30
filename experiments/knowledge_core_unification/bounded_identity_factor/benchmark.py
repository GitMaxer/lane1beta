"""Repeated actual HMCE source checks: geometry storage only, not RSS/native speed."""
import json,time,sys,hashlib
from bounded_factor import BoundedFactor,h
from test_hmce_identity_factor import witness

def run(seed,dim,n):
 b=h.ib.IdentityBinding();rows=[witness(b,f's{i}',0,f'id{i}',f'Name{i}') for i in range(n)]
 old=h.OpaqueIdentityFactor(b,seed,dim);new=BoundedFactor(b,seed,dim,max_entries=n,max_bytes=n*((dim+7)//8))
 old.set_reference(*rows[0]);new.set_reference(*rows[0]);runs=[]
 for obj in (old,new):
  out=[];t=time.perf_counter_ns()
  for i in range(n*8):out.append(obj.issue(*rows[(i*19)%n]).values)
  runs.append((time.perf_counter_ns()-t,hashlib.sha256(b''.join(out)).hexdigest()))
 assert runs[0][1]==runs[1][1]
 return dict(seed=seed,dim=dim,n=n,exact_receipts=n*8,digest=runs[0][1],raw_sign_payload=sum(len(v)for v in old._cache.values()),old_ns=runs[0][0],packed_ns=runs[1][0],**new.stats())
if __name__=='__main__':
 x=[run(s,d,128)for s,d in ((9131,516),(9133,516),(9151,2048),(9157,527))];open(sys.argv[1],'w').write(json.dumps(x,indent=2)+'\n');print(json.dumps(x,indent=2))
