"""Support-only heterogeneous native g map candidate frontier.
No source identity, amplitude, outcome or held answer enters selection.
Exact reciprocal sum is a conservative input-mass upper bound for fields with
each supported coordinate in [0,1], not actual physical precision or event rate.
"""
from fractions import Fraction as F
from itertools import product
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class Option:
 widths:tuple
 batches:tuple
 reciprocal:F
 @property
 def key(self):return (max(self.batches),sum(self.batches),self.reciprocal,self.widths)
 @property
 def metrics(self):return self.key[:3]

def _check(g):
 if len(g)!=2:raise ValueError('two independent native zones')
 out=[]
 for row in g:
  ids=set();eids=set();x=[]
  for b,e,v in row:
   if type(b) is not int or type(e) is not int or b<0 or e<0 or b in ids or e in eids or not math.isfinite(float(v)) or v<=1e-6:raise ValueError('unique positive native afferents')
   ids.add(b);eids.add(e);x.append((b,e,F(float(v))))
  if len(x)<3:raise ValueError('insufficient positive native branch capacity')
  out.append(tuple(sorted(x,key=lambda t:(-t[2],t[0]))))
 return tuple(out)

def _option(g,n,k):
 r=F(0);bs=[]
 for row,N,K in zip(g,n,k,strict=True):
  if K<3 or K>len(row):raise ValueError('physical branch capacity')
  bs.append((N+K-1)//K)
  r+=sum((1/row[i%K][2] for i in range(N)),F(0))
 return Option(tuple(k),tuple(bs),r)

def frontier(gains,support_counts):
 g=_check(gains);n=tuple(support_counts)
 if len(n)!=2 or any(type(x) is not int or not 0<=x<=128 for x in n) or not sum(n):raise ValueError('known positive support geometry')
 common=min(map(len,g));base=_option(g,n,(common,common))
 allopt=[_option(g,n,k) for k in product(*(range(3,len(row)+1) for row in g))]
 def dominates(a,b):return all(x<=y for x,y in zip(a.metrics,b.metrics)) and any(x<y for x,y in zip(a.metrics,b.metrics))
 pareto=tuple(sorted((b for b in allopt if not any(dominates(a,b) for a in allopt)),key=lambda x:x.key))
 latency=min(allopt,key=lambda x:x.key)
 precision=min((x for x in allopt if x.reciprocal<=base.reciprocal),key=lambda x:x.key)
 budget=min((x for x in allopt if x.reciprocal<=F(11,10)*base.reciprocal),key=lambda x:x.key)
 return dict(baseline=base,latency_first=latency,precision_noninferior=precision,geometry_budget_10pct=budget,pareto=pareto,options=len(allopt),valid=tuple(map(len,g)))

def fit_live(trees,positions,support_counts,policy='precision_noninferior'):
 from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid,SparseCodec
 if policy not in ('latency_first','precision_noninferior','geometry_budget_10pct'):raise ValueError('predeclared geometry policy')
 q=frontier([valid(t) for t in trees],support_counts);w=q[policy].widths
 return tuple(SparseCodec.fit(t,p,k) for t,p,k in zip(trees,positions,w,strict=True)),q
