"""Bounded role-factor proposal only, exact commitment verification separated."""
from __future__ import annotations
import hashlib,json,time
import numpy as np
MODES=('sign','restart_sign','softmax','relu','mixed')

def commitment(indices):return hashlib.sha256(b'lane.orange.factor-receipt.v1\0'+json.dumps(list(indices),separators=(',',':')).encode()).hexdigest()

def sgn(x):return np.where(x>=0,1.,-1.).astype(np.float32)

def solve(query,books,allowed,proof,mode,seed,budget=64):
 if mode not in MODES or type(seed)is not int or type(budget)is not int or budget<4 or budget%4 or budget>256:raise ValueError('bounded factor search')
 if not isinstance(query,np.ndarray)or query.ndim!=1 or not np.all((query==1)|(query==-1))or not 2<=len(books)<=5 or len(books)!=len(allowed):raise ValueError('bipolar query/codebook')
 if proof is not None and (type(proof)is not str or len(proof)!=64 or any(c not in '0123456789abcdef'for c in proof)):raise ValueError('proof')
 scoped=[];ids=[]
 for b,a in zip(books,allowed):
  if b.ndim!=2 or b.shape[1]!=len(query)or not np.all((b==1)|(b==-1))or not 1<=len(a)<=len(b)or any(type(i)is not int or not 0<=i<len(b)for i in a)or len(set(a))!=len(a):raise ValueError('factor domain')
  ids.append(tuple(a));scoped.append(np.ascontiguousarray(b[list(a)],dtype=np.float32))
 if proof is None:return dict(status='no_source_commitment',candidate=None,sweeps=0,logical_scores=0,best_raw=None,best_score=None,repeats=0)
 sequence=(['sign']*4 if mode=='restart_sign' else ['sign','sign','softmax','softmax']if mode=='mixed'else[mode]);per=budget//len(sequence);rng=np.random.default_rng(seed);q=query.astype(np.float32);dim=len(q);seen=set();best=None;best_sc=-2.;sweeps=work=repeats=0
 for j,method in enumerate(sequence):
  if j==0:est=[sgn(b.sum(0))for b in scoped]
  else:est=[sgn(b.T@rng.normal(0,1,len(b)).astype(np.float32))for b in scoped]
  for _ in range(per):
   sweeps+=1
   for f,b in enumerate(scoped):
    z=q.copy()
    for k,e in enumerate(est):
     if k!=f:z*=e
    scores=(b@z)/dim;work+=len(b)
    if method=='sign':est[f]=sgn(b.T@scores)
    elif method=='softmax':
     w=np.exp(20*(scores-scores.max()));w/=w.sum();est[f]=sgn(b.T@w)
    else:
     w=np.maximum(scores,0.);w=w/w.sum()if w.sum()>0 else np.full(len(b),1./len(b),dtype=np.float32);est[f]=b.T@w
   index=tuple(ids[f][int(np.argmax(np.abs(b@est[f])))]for f,b in enumerate(scoped));work+=sum(len(b)for b in scoped)
   if index in seen:repeats+=1
   else:seen.add(index)
   composite=np.prod(np.stack([b[i]for b,i in zip(books,index)]),axis=0);score=float(np.mean(q*composite))
   if score>best_sc:best_sc=score;best=index
   if commitment(index)==proof:return dict(status='verified',candidate=index,sweeps=sweeps,logical_scores=work,best_raw=best,best_score=best_sc,repeats=repeats)
 return dict(status='budget_refused',candidate=None,sweeps=sweeps,logical_scores=work,best_raw=best,best_score=best_sc,repeats=repeats)
