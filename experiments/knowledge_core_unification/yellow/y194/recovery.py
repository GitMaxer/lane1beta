"""Pure prospective chronological source recovery floor (not source authority)."""
import numpy as np
def req(v,m):
 if not v:raise ValueError(m)
def margins(S,y):
 a=S.copy();i=np.arange(len(y));target=a[i,y].copy();a[i,y]=-np.inf;return target-a.max(1)
def floor_cap(S,D,y,eligible,f=.01):
 S=np.asarray(S,np.float64);D=np.asarray(D,np.float64);y=np.asarray(y);eligible=np.asarray(eligible)
 req(S.ndim==2 and D.shape==S.shape and 0<len(S)<=4096 and 2<=S.shape[1]<=65536 and y.shape==(len(S),)and np.issubdtype(y.dtype,np.integer)and np.all((0<=y)&(y<S.shape[1]))and eligible.dtype==np.bool_ and eligible.shape==y.shape and np.isfinite(S).all()and np.isfinite(D).all()and np.isfinite(f)and 0<=f<=.05,"finite bounded source margin cap")
 i=np.arange(len(y));m=margins(S,y);floor=np.minimum(m,f)
 req(np.all(m[eligible]>1e-5),"only actually positive recovered source")
 gaps=S[i,y][:,None]-S;slopes=D[i,y][:,None]-D
 active=eligible[:,None]&(slopes<0);active[i,y]=False
 if not np.any(active):return 1.
 safe=gaps-floor[:,None]
 a=float(np.min(np.maximum(safe[active]-1e-7,0.)/(-slopes[active])))
 return min(1.,max(0.,a-1e-10))
class Chronology:
 def __init__(self,source_keys):
  self.keys=tuple(source_keys);req(0<len(self.keys)<=4096 and len(set(self.keys))==len(self.keys),"bounded unique source inventory")
  self.ever=None;self.previous=None;self.observations=0
 def observe(self,keys,m):
  m=np.asarray(m,np.float64);req(tuple(keys)==self.keys and m.shape==(len(self.keys),)and np.isfinite(m).all(),"actual same source inventory")
  if self.ever is None:self.ever=(m<=0)
  else:self.ever|=m<=0
  self.previous=m.copy();self.observations+=1
 def eligible(self,keys,m):
  m=np.asarray(m,np.float64);req(tuple(keys)==self.keys and self.previous is not None and np.array_equal(m,self.previous),"actual chronological source observation required")
  return self.ever & (m>1e-5)
