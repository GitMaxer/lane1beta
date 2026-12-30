"""Frozen full-vocabulary score forecast for sparse local column updates.

No W mutation, native authorization or future-physiology guarantee.
"""
from dataclasses import dataclass
import numpy as np
import hashlib

@dataclass(frozen=True)
class Candidate:
 source:str
 context:int
 pin:str
 columns:np.ndarray
 delta:np.ndarray

def require(c,msg):
 if not c:raise ValueError(msg)

def margins(s,y):
 t=s[np.arange(len(y)),y].copy();q=s.copy();q[np.arange(len(y)),y]=-np.inf;return t-q.max(axis=1)

def objective(m,start,penalty=4.):
 return float(-np.logaddexp(0.,-m).sum()-penalty*np.maximum(np.clip(start,0.,.05)-m,0.)[start>0].sum())

def top_prefix(s,k):
 n,v=s.shape;keep=min(v,k+2)
 if keep==v:return np.broadcast_to(np.arange(v),(n,v))
 return np.argpartition(s,-keep,axis=1)[:,-keep:].copy()

def sparse_margin(s,y,c,d,top):
 rows=np.arange(len(y));target=s[rows,y].copy();v=s.shape[1]
 # Membership check avoids quadratic broadcasts across candidate columns.
 changed=np.zeros(v,dtype=bool);changed[c]=True
 keep=(~changed[top])&(top!=y[:,None]);unch=np.where(keep,np.take_along_axis(s,top,axis=1),-np.inf).max(axis=1)
 altered=s[:,c]+d;target_hit=c[None,:]==y[:,None];hit=target_hit.any(axis=1)
 if np.any(hit):target[hit]=altered[hit,target_hit[hit].argmax(axis=1)]
 new=np.where(target_hit,-np.inf,altered).max(axis=1) if len(c)else np.full(len(y),-np.inf)
 return target-np.maximum(unch,new)

def choose(s,y,candidates,current,quota=2,penalty=4.,mode='sparse',shortlist=None):
 s=np.asarray(s,dtype=np.float64);y=np.asarray(y,dtype=np.int64)
 require(s.ndim==2 and 0<len(s)<=512 and 1<s.shape[1]<=65536 and y.shape==(len(s),)and np.isfinite(s).all()and np.all((0<=y)&(y<s.shape[1])),'bounded finite scores')
 require(mode in('sparse','dense','shortlist')and type(quota)is int and quota>0 and np.isfinite(penalty)and penalty>=0,'bounded objective')
 candidates=tuple(candidates);require(0<len(candidates)<=512 and len({c.source for c in candidates})==len(candidates),'unique candidate sources')
 n,v=s.shape;k=0
 for c in candidates:
  require(type(c.source)is str and c.source and c.context in(0,1) and current.get(c.source)==c.pin and isinstance(c.pin,str)and len(c.pin)==64 and all(x in '0123456789abcdef'for x in c.pin),'current explicit source pin')
  a=c.columns;d=c.delta;require(type(a)is np.ndarray and a.ndim==1 and a.dtype.kind in'iu'and len(a)<=v and np.all((0<=a)&(a<v))and np.all(a[1:]>a[:-1]) and type(d)is np.ndarray and d.dtype==np.float64 and d.shape==(n,len(a))and np.isfinite(d).all(),'sorted unique sparse finite columns');k=max(k,len(a))
 if mode=='shortlist':
  sh=np.asarray(shortlist,dtype=np.int64);require(sh.ndim==1 and len(sh)>1 and np.all((0<=sh)&(sh<v))and len(np.unique(sh))==len(sh)and np.isin(y,sh).all(),'shortlist contains targets');ix=np.full(v,-1,dtype=np.int64);ix[sh]=np.arange(len(sh));old=candidates;candidates=tuple(Candidate(c.source,c.context,c.pin,ix[c.columns[np.isin(c.columns,sh)]],c.delta[:,np.isin(c.columns,sh)])for c in old);s=s[:,sh];y=ix[y];mode='dense'
 s=s.copy();start=margins(s,y);m=start.copy();chosen=[];receipts=[];comparisons=0;audit=hashlib.sha256()
 for _ in range(quota):
  for ctx in (0,1):
   pool=[c for c in candidates if c.context==ctx and c.source not in chosen];require(bool(pool),'balanced quota exceeds current sources')
   top=top_prefix(s,k)if mode=='sparse'else None;results=[]
   for c in pool:
    if mode=='sparse':mc=sparse_margin(s,y,c.columns,c.delta,top)
    else:
     q=s.copy();q[:,c.columns]+=c.delta;mc=margins(q,y)
    u=objective(mc,start,penalty);audit.update(c.source.encode()+b"\0"+np.asarray(mc,dtype="<f8").tobytes()+np.asarray(u,dtype="<f8").tobytes());results.append((u,c.source,c,mc));comparisons+=len(m)
   u,_,c,mc=min(results,key=lambda z:(-z[0],z[1]));receipts.append(dict(source=c.source,utility_gain=u-objective(m,start,penalty),margins=mc.tolist()));s[:,c.columns]+=c.delta;m=mc;chosen.append(c.source)
 return dict(chosen=chosen,receipts=receipts,before=start.tolist(),after=m.tolist(),objective=objective(m,start,penalty)-objective(start,start,penalty),margin_comparisons=comparisons,all_candidate_margin_objective_sha=audit.hexdigest(),execution_permitted=False)
