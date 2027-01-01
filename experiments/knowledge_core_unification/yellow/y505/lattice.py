"""Choose actual FP32 dendritic input on its representable lattice.
Difference is exact dyadic y−x, not rounded FP32 subtraction. Detached,
own current base only; no physical claim without actual branch inverse.
"""
from fractions import Fraction as F
import numpy as np
from hashlib import sha256
import json

def exact(x):return F(float(x))
def pair(x):return (x.numerator,x.denominator)
def hash_array(x):return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def digest(x):return sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def allocate(base,target,*,radius=4,error_limit=2e-7,state_limit=100000):
 x=np.asarray(base);q=np.asarray(target)
 if x.dtype!=np.float32 or q.dtype!=np.float32 or x.size!=q.size or not np.isfinite(x).all() or not np.isfinite(q).all() or np.any(q<0):raise ValueError('finite FP32 positive intended support')
 if type(radius) is not int or not 1<=radius<=8 or not 0<error_limit<=2e-7 or type(state_limit) is not int or not 1<=state_limit<=100000:raise ValueError('predeclared bounded actual lattice')
 a=x.ravel();b=q.ravel();ids=np.flatnonzero(b>0)
 if len(ids)>14:raise ValueError('bounded branch support')
 wanted=sum(map(exact,b),F(0));bound=exact(error_limit)
 def result(status,vals,states):
  y=a.copy()
  if vals is not None:y[ids]=vals
  d=[exact(v)-exact(p) for p,v in zip(a,y)]
  er=[abs(v-exact(t)) for v,t in zip(d,b)]
  receipt=dict(status=status,base_sha=hash_array(x),target_sha=hash_array(q),actual_input_sha=hash_array(y),target_total=pair(wanted),actual_total=pair(sum(d,F(0))),exact_increments=[pair(v) for v in d],max_error=float(max(er,default=F(0))),radius=radius,error_limit=error_limit,states=states)
  return y.reshape(x.shape),dict(receipt,sha=digest(receipt))
 if not len(ids):return result('exact',[],1)
 dp={F(0):(F(0),(),())}
 for i in ids:
  center=np.float32(a[i]+b[i]);lo=hi=center;choices={0:center}
  for k in range(1,radius+1):
   lo=np.nextafter(lo,np.float32(-np.inf));hi=np.nextafter(hi,np.float32(np.inf));choices[-k]=lo;choices[k]=hi
  opts=[]
  for k,v in sorted(choices.items()):
   if not np.isfinite(v):continue
   d=exact(v)-exact(a[i]);err=d-exact(b[i])
   if d>0 and abs(err)<=bound:opts.append((k,v,err))
  nxt={}
  for s,(cost,seq,values) in dp.items():
   for k,v,err in opts:
    c=(cost+err*err,seq+(k,),values+(v,));key=s+err
    if key not in nxt or c[:2]<nxt[key][:2]:nxt[key]=c
    if len(nxt)>state_limit:return result('bounded_refusal',None,len(nxt))
  dp=nxt
  if not dp:break
 if F(0) not in dp:return result('exact_total_refusal',None,len(dp))
 out,r=result('exact',dp[F(0)][2],len(dp));assert r['actual_total']==r['target_total'] and r['max_error']<=error_limit
 return out,r
