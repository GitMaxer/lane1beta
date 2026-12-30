"""Exact bounded alternating source-only order optimization."""
import functools,itertools
import numpy as np
def scores(Q,center=False):
 X=np.asarray(Q,np.float64);n=len(X)
 if X.ndim!=2 or n<2 or not np.isfinite(X).all():raise ValueError("finite source observations")
 if center:X=X-X.mean(0)
 norm=np.linalg.norm(X,axis=1)
 if np.any(norm<=1e-12):raise ValueError("degenerate measured feature")
 C=np.clip((X/norm[:,None])@(X/norm[:,None]).T,-1.,1.)
 r=(1+(C.sum(1)-C.diagonal())/(n-1))/2
 a=(1-C)/(2*(n-1));slots=np.arange(n,dtype=float)/(n-1);b=slots/slots.sum()
 return a,r,b
def value(p,a,r,b):
 p=np.asarray(p,dtype=int);return float(.5*(a[p[:-1],p[1:]].sum()+b@r[p]))
def exact(a,r,b,groups):
 n=len(r);groups=tuple(groups)
 if n>14 or n%2 or len(groups)!=n or groups.count(0)!=n//2 or groups.count(1)!=n//2:raise ValueError("bounded balanced two-context path")
 @functools.lru_cache(None)
 def solve(mask,last):
  if mask==(1<<n)-1:return 0.,()
  pos=mask.bit_count();k=pos%2;best=(-np.inf,())
  for i,g in enumerate(groups):
   if g!=k or mask&(1<<i):continue
   v,tail=solve(mask|(1<<i),i);v+=.5*(b[pos]*r[i]+(a[last,i]if last>=0 else 0))
   cand=(v,(i,)+tail)
   if v>best[0]+1e-14 or abs(v-best[0])<=1e-14 and cand[1]<best[1]:best=cand
  return best
 v,p=solve(0,-1);assert abs(v-value(p,a,r,b))<1e-12
 return v,p,solve.cache_info().currsize
def enumerate_paths(a,r,b,groups,pinned):
 L=np.array(list(itertools.permutations([i for i,g in enumerate(groups)if g==0])));R=np.array(list(itertools.permutations([i for i,g in enumerate(groups)if g==1])))
 n=len(groups);v0={k:value(p,a,r,b)for k,p in pinned.items()};below={k:0 for k in pinned};equal={k:0 for k in pinned};best=-np.inf;count=0
 for left in L:
  P=np.empty((len(R),n),int);P[:,::2]=left;P[:,1::2]=R
  v=.5*(a[P[:,:-1],P[:,1:]].sum(1)+(r[P]*b).sum(1));best=max(best,float(v.max()));count+=len(v)
  for k,y in v0.items():below[k]+=int((v<y-1e-12).sum());equal[k]+=int((np.abs(v-y)<=1e-12).sum())
 return dict(count=count,max=best,pinned={k:dict(value=v0[k],percentile=(below[k]+.5*equal[k])/count,strictly_below=below[k],ties=equal[k])for k in pinned})
