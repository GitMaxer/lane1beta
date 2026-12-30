"""Read-only approximate HDC candidate proposal over current native SBC window."""
import time,threading,weakref,heapq
import numpy as np
from banked_bipolar import FastBank
from native_dht_window import NativeDHTWindow,require
from tools.probes.deep_research.historical_exact_dht import _codes,_active
from osc_recognition import rng

def signs(z):return np.where(z>=0,1,-1).astype(np.int8)
class TensorDHTShadow:
 def __init__(self,owner,seed,d):
  require(type(seed)is int and d in(32,64),'bounded shadow geometry');self.window=NativeDHTWindow(owner,validator='vectorized');self._owner=weakref.ref(owner);self.tid=threading.get_ident();self.d=d;self.S,self.B,self.W=self.window.history.geometry;self.rows=self.window.history._rows;require(self.S==4 and len(self.rows)>0,'four native resident shards');self.ids=tuple(r.episode_id for r in self.rows);n=len(self.ids);self.books=[];self.keys=[];self.traces=[];self.expanded=[]
  addresses=np.asarray([r.original_codes for r in self.rows],dtype=np.int16)
  for sh in range(self.S):
   p=FastBank(seed*1009+sh,(d,d),n);self.books.append(p);kt=[];bf=[]
   for j in range(2):
    g=rng(seed,'native-sbc-position-symbol',[sh,j,d]);table=g.integers(0,2,(self.B,1 if sh==1 else self.W,d),dtype=np.int8)*2-1;kt.append(table);packed=np.unpackbits(p.books[j],axis=1,bitorder='little',count=d).astype(np.int8)*2-1;bf.append(packed)
   self.keys.append(kt);self.expanded.append(bf)
   a,b=self._keys(sh,addresses[:,sh,:]);f=(a*bf[0]).astype(np.int32);g=(b*bf[1]).astype(np.int32);trace=f.T@g;require(np.max(np.abs(trace))<=32767,'native candidate trace overflow');self.traces.append(trace.astype(np.int16))
  self.window._check(owner)
 def _keys(self,sh,a):
  z=[];ix=np.arange(self.B);zero=round(.5*(self.W-1));active=a!=(zero+3*ix)%self.W
  for t in self.keys[sh]:
   raw=t[ix[None,:],np.zeros_like(a)if sh==1 else a]
   if sh==1:raw=raw*active[:,:,None]
   z.append(signs(raw.sum(axis=1,dtype=np.int32)))
  return z
 def candidate_scores(self,q):
  a=np.asarray(q,dtype=np.int16);z=np.zeros(len(self.ids),dtype=np.int32)
  for sh in range(self.S):
   k0,k1=self._keys(sh,a[sh:sh+1]);t=self.traces[sh].astype(np.int32)*k0[0,:,None]*k1[0,None,:];f,g=self.expanded[sh];z+=np.sum((f.astype(np.int32)@t)*g.astype(np.int32),axis=1,dtype=np.int32)
  return z
 def exact_subset(self,q,indices,k):
  qa=_active(q[1],self.W);hits=[]
  for j in indices:
   r=self.rows[int(j)];score=0.;n=0
   for i,(a,b)in enumerate(zip(q,r.original_codes,strict=True)):
    if i==1:
     dg=_active(b,self.W);u=(qa|dg).bit_count();sim=(qa&dg).bit_count()/u if u else 0.
    else:sim=sum(x==y for x,y in zip(a,b,strict=True))/self.B
    if sim>=.25:score+=sim*(1.+.05*r.salience);n+=1
   if n:hits.append((r.episode_id,score,n))
  return tuple(heapq.nsmallest(k,hits,key=lambda z:(-z[1],z[0])))
 def query(self,owner,queries,limit=64,k=5):
  require(self._owner()is owner and self.tid==threading.get_ident()and type(queries)is tuple and 1<=len(queries)<=128 and type(limit)is int and 1<=limit<=9600 and type(k)is int and 1<=k<=64 and all(_codes(q,self.S,self.B,self.W)for q in queries),'bounded current query');self.window._check(owner);out=[]
  for q in queries:
   score=self.candidate_scores(q);ix=np.argsort(-score,kind='stable')[:limit];out.append((tuple(self.ids[int(i)]for i in ix),self.exact_subset(q,ix,k)))
  self.window._check(owner);return tuple(out)
 def close(self):self.window.close()
 @property
 def bytes(self):return dict(trace=sum(t.nbytes for t in self.traces),pointer_packed=sum(p.book_bytes for p in self.books),key_tables=sum(t.nbytes for v in self.keys for t in v),expanded_pointer_cache=sum(x.nbytes for v in self.expanded for x in v))
