"""Active-only exact SBC score cache, no semantic/source authority."""
from pathlib import Path
import ctypes,math
import numpy as np
from incremental_sbc import full
from versioned_bundle import VersionedBundle,commitment,require
from sparse_block_bundle import SparseBlockBundle,bind

class ActiveDecrement:
 def __init__(self,store,binary,dtype):
  require(type(store)is SparseBlockBundle and dtype in(np.int32,np.int64),'SBC active score type');self.width=store.width;self.blocks=store.blocks;self.vocab=store.vocab;self.dtype=np.dtype(dtype)
  self.lib=ctypes.CDLL(str(Path(binary).resolve(strict=True)));self.kernel=self.lib.lane_sbc_active32 if dtype==np.int32 else self.lib.lane_sbc_active64
  a=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS');s=np.ctypeslib.ndpointer(dtype,flags='C_CONTIGUOUS');size=ctypes.c_size_t
  self.kernel.argtypes=[s,a,a,a,a,size,size,size,size,size];self.kernel.restype=None
  self.offsets=np.zeros((store.blocks,store.width+1),dtype=np.int32);self.pointers=np.empty((store.blocks,store.vocab),dtype=np.int32)
  for b in range(store.blocks):
   code=store.book[:,b].astype(np.int32);self.pointers[b]=np.argsort(code,kind='stable');self.offsets[b,1:]=np.cumsum(np.bincount(code,minlength=store.width))
  require(np.all(self.offsets[:,-1]==store.vocab),'complete pointer postings')
 def update(self,scores,keys,removed):
  keys=np.ascontiguousarray(keys,dtype=np.int32);removed=np.ascontiguousarray(removed,dtype=np.int32)
  require(scores.dtype==self.dtype and scores.flags.c_contiguous and scores.shape==(len(keys),self.vocab)and keys.shape==(len(keys),self.blocks)and removed.shape==(len(removed),self.blocks)and np.all((keys>=0)&(keys<self.width))and np.all((removed>=0)&(removed<self.width)),'typed active address')
  self.kernel(scores,keys,self.offsets,self.pointers,removed,len(keys),self.vocab,self.blocks,self.width,len(removed))
 @property
 def nbytes(self):return self.offsets.nbytes+self.pointers.nbytes

def active_peel(store,policy,binary,dtype=np.int32,cap=8,max_rounds=32,shadow=False):
 require(type(store)is SparseBlockBundle and dtype in(np.int32,np.int64)and policy in('all','priority')and type(cap)is int and 1<=cap<=32 and type(max_rounds)is int and 1<=max_rounds<=64 and type(shadow)is bool,'bounded active policy')
 epoch=store.epoch;directory=dict(store.directory);raw=[q.copy()for q in store.bundles];by=[[]for _ in raw]
 for k,e in sorted(directory.items()):by[e.shard].append(k)
 verified={};attempts={k:0 for k in directory};reports=[];score_rows=0;update_rows=0;update_rounds=0;full_rounds=0;matrix_bytes=0;dec=ActiveDecrement(store,binary,dtype)
 def build(residual,keys):
  s=full(store,residual,keys);require(np.all(np.abs(s)<2**23),'exact 32-bit bound');return s.astype(dtype,copy=False)
 for j,keys in enumerate(by):
  residual=raw[j].astype(np.int32);rem=list(keys);codes={k:store._query_code(k)for k in keys};rejected={k:set()for k in keys};fraction=1. if policy=='all'else .25;rounds=[];active=list(keys)
  km=np.ascontiguousarray([codes[k]for k in active],dtype=np.int32).reshape(len(active),store.blocks);scores=build(residual,km);matrix_bytes=max(matrix_bytes,scores.nbytes+km.nbytes);score_rows+=len(active);full_rounds+=1
  for rnd in range(max_rounds):
   require(active==[k for k in rem if attempts[k]<min(cap,store.vocab)],'active score roster')
   if not active:break
   ranked=[]
   for i,k in enumerate(active):
    row=scores[i].astype(np.float64);row[list(rejected[k])]=-np.inf;p=int(row.argmax());top=float(row[p]);row[p]=-np.inf;gap=top-float(row.max());ranked.append((k,p,gap,top))
   if policy=='priority':ranked=sorted(ranked,key=lambda z:(-z[2],-z[3],z[0]))[:math.ceil(fraction*len(ranked))]
   confirmed=[]
   for k,p,_,_ in ranked:
    require(p not in rejected[k],'repeat failed proof');attempts[k]+=1;e=directory[k]
    if commitment(k,e.revision,p)==e.commitment:confirmed.append((k,p))
    else:rejected[k].add(p)
   removed=[]
   for k,p in confirmed:
    verified[k]=p;residual=VersionedBundle._checked(store,residual.astype(np.int64)-store._binding_code(codes[k],p).astype(np.int64));removed.append(bind(codes[k],store.book[p],store.width))
   require(store.d*int(np.abs(residual.astype(np.int64)).max())<2**23,'exact bounded residual score')
   found={k for k,_ in confirmed};rem=[k for k in rem if k not in found];rounds.append(dict(round=rnd+1,scored=len(active),tested=len(ranked),fraction=fraction,verified=len(confirmed),remaining=len(rem)))
   idx=[i for i,k in enumerate(active)if k not in found and attempts[k]<min(cap,store.vocab)];subset=[active[i]for i in idx]
   if len(idx)!=len(active):km=np.ascontiguousarray(km[idx]);scores=np.ascontiguousarray(scores[idx])
   active=subset
   if removed and active:
    if len(removed)<=store.width//2:dec.update(scores,km,np.array(removed,dtype=np.int32));update_rounds+=1;update_rows+=len(active)
    else:scores=build(residual,km);score_rows+=len(active);full_rounds+=1
   if shadow:require(np.array_equal(scores,build(residual,km)),'active exact score shadow')
   if policy=='priority':fraction=.25 if found else min(1.,fraction*2)
   if not ranked:break
  expected=raw[j].astype(np.int64)
  for k in keys:
   if k in verified:expected-=store._binding_code(codes[k],verified[k]).astype(np.int64)
  require(np.array_equal(residual,expected),'active exact residual');reports.append(dict(shard=j,rounds=rounds,unresolved=len(rem)))
 require(store.epoch==epoch and store.directory==directory and all(np.array_equal(a,b)for a,b in zip(raw,store.bundles)),'stale source window')
 require(all(directory[k].commitment==commitment(k,directory[k].revision,p)for k,p in verified.items())and all(n<=cap for n in attempts.values()),'verification/budget')
 return dict(epoch=epoch,verified=verified,unresolved=set(directory)-set(verified),proof_tests=sum(attempts.values()),score_rows=score_rows,reports=reports,incremental_rounds=update_rounds,full_rounds=full_rounds,incremental_rows=update_rows,matrix_posting_bytes=matrix_bytes+dec.nbytes)
