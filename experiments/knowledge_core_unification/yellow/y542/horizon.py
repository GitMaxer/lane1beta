"""Finite two-tick action-conditioned native preview selection.
Each candidate receipt is separately verified by the native caller.
The key is only a speculative planning objective: no future event receipt
can advance the committed cursor or constitute current physical authority.
"""
from fractions import Fraction as F

def cost(x):
 if type(x['cost_tonic']) is not int or x['cost_tonic']<0:raise ValueError('nonnegative tonic')
 v=x['cost_branch']
 if len(v)!=2 or any(type(i) is not int for i in v) or v[1]<=0 or F(*v)<0:raise ValueError('exact rational branch')
 return F(*v),x['cost_tonic']
def key(current,future):
 if current['status']!='qualified' or future is not None and future['status']!='qualified':raise ValueError('actual speculative verdict')
 s=tuple(current['subset']);t=tuple(future['subset']) if future else ()
 for p in (s,t):
  if p!=tuple(sorted(set(p))) or any(type(i) is not int or i not in (0,1) for i in p):raise ValueError('fixed candidate subset')
 m,u=cost(current);n,v=cost(future) if future else (F(0),0)
 # Maximize verified two-slot progress, prefer earlier progress, then lower
 # represented branch mass and tonic; deterministic tie by subsets.
 return (-len(s)-len(t),-len(s),m+n,u+v,s,t)
def choose(candidates):
 best=None;bestkey=None;future=None
 for c in candidates:
  if c['status']!='qualified':continue
  options=[None]+[v for v in c['second'] if v['status']=='qualified']
  for f in options:
   k=key(c,f)
   if bestkey is None or k<bestkey:best,bestkey,future=c,k,f
 return best,future
