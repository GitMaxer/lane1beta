"""Exact support-only whole-facet bin packing for structured resonance.
No source/answer/amplitude enters grouping. Groups are distinct facets with
one to four positive poles; bins are qualified-event batch candidates.
"""
from functools import lru_cache
from itertools import product
from fractions import Fraction as F
import math

def groups(positions):
 p=tuple(sorted(positions))
 if len(set(p))!=len(p) or any(type(i) is not int or not 0<=i<128 for i in p):raise ValueError('unique positive zone coordinates')
 return tuple(tuple(i for i in p if i//4==j) for j in sorted({i//4 for i in p}))
def pack(positions,gains):
 """Exact min number of whole-facet bins; min reciprocal upper bound as
 secondary key. Branch gain order descending, no use of actual h amplitudes.
 """
 g=tuple(sorted((F(float(v)) for v in gains),reverse=True));K=len(g)
 if not 3<=K<=16 or any(v<=F(1,10**6) for v in g):raise ValueError('positive physical gains')
 facets=groups(positions)
 if any(len(x)>K for x in facets):raise ValueError('whole-facet cannot fit physical capacity')
 buckets=tuple(tuple(x for x in facets if len(x)==i) for i in range(1,5));cnt=tuple(len(x) for x in buckets)
 patterns=[]
 for q in product(*(range(min(K//i,n)+1) for i,n in enumerate(cnt,1))):
  used=sum(i*c for i,c in enumerate(q,1))
  if used and used<=K:
   cost=sum((1/v for v in g[:used]),F(0));patterns.append((q,cost))
 patterns.sort(key=lambda t:(-sum(i*c for i,c in enumerate(t[0],1)),t[0]))
 @lru_cache(None)
 def solve(n):
  if not any(n):return 0,F(0),()
  best=None
  for q,cost in patterns:
   if any(x>y for x,y in zip(q,n)):continue
   v=solve(tuple(y-x for x,y in zip(q,n)));c=(v[0]+1,v[1]+cost,(q,)+v[2])
   if best is None or c<best:best=c
  if best is None:raise ValueError('no exact whole-facet packing')
  return best
 bins,cost,patterns=solve(cnt);used=[0]*4;out=[]
 for pat in patterns:
  slot=[]
  for i,q in enumerate(pat):
   for j in range(q):slot.extend(buckets[i][used[i]+j])
   used[i]+=q
  out.append(tuple(sorted(slot)))
 assert sorted(v for z in out for v in z)==sorted(positions) and all(0<len(b)<=K for b in out) and all(sum(set(x)<=set(b) for b in out)==1 for x in facets)
 return dict(bins=tuple(out),count=bins,bound=cost,states=solve.cache_info().currsize)

def split_count(bins):
 p=[i for b in bins for i in b];g=groups(p)
 return sum(sum(bool(set(f)&set(b)) for b in bins)>1 for f in g)

def contiguous(positions,gains):
 p=tuple(sorted(positions));K=len(gains);g=sorted((F(float(v)) for v in gains),reverse=True)
 bins=tuple(p[i:i+K] for i in range(0,len(p),K))
 return dict(bins=bins,count=len(bins),bound=sum((sum((1/v for v in g[:len(b)]),F(0)) for b in bins),F(0)),splits=split_count(bins))
