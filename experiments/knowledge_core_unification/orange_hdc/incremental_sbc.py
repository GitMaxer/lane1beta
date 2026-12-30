"""Exact incremental score cache for verified SBC cancellation (diagnostic)."""
from pathlib import Path
import ctypes,math
import numpy as np
from batch_peeling import score_batch
from versioned_bundle import VersionedBundle,commitment,require
from sparse_block_bundle import SparseBlockBundle,bind

class SparseDecrement:
 def __init__(self,store,binary):
  require(type(store)is SparseBlockBundle,'SBC store only');self.width=store.width;self.blocks=store.blocks;self.vocab=store.vocab
  self.lib=ctypes.CDLL(str(Path(binary).resolve(strict=True)));self.kernel=self.lib.lane_sbc_decrement
  a=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS');s=np.ctypeslib.ndpointer(np.int64,flags='C_CONTIGUOUS');size=ctypes.c_size_t
  self.kernel.argtypes=[s,a,a,a,a,size,size,size,size,size];self.kernel.restype=None
  self.offsets=np.zeros((store.blocks,store.width+1),dtype=np.int32);self.pointers=np.empty((store.blocks,store.vocab),dtype=np.int32)
  for b in range(store.blocks):
   code=store.book[:,b].astype(np.int32);self.pointers[b]=np.argsort(code,kind='stable');self.offsets[b,1:]=np.cumsum(np.bincount(code,minlength=store.width))
  require(np.all(self.offsets[:,-1]==store.vocab),'complete pointer postings')
 def update(self,scores,keys,removed):
  keys=np.ascontiguousarray(keys,dtype=np.int32);removed=np.ascontiguousarray(removed,dtype=np.int32)
  require(scores.dtype==np.int64 and scores.flags.c_contiguous and scores.shape==(len(keys),self.vocab)and keys.shape==(len(keys),self.blocks)and removed.shape==(len(removed),self.blocks)and np.all((keys>=0)&(keys<self.width))and np.all((removed>=0)&(removed<self.width)),'typed sparse update address')
  self.kernel(scores,keys,self.offsets,self.pointers,removed,len(keys),self.vocab,self.blocks,self.width,len(removed))
 @property
 def nbytes(self):return self.offsets.nbytes+self.pointers.nbytes

def full(store,residual,keys):
 return np.ascontiguousarray(np.concatenate([score_batch(store,residual,keys[i:i+64])for i in range(0,len(keys),64)],axis=0),dtype=np.int64)if len(keys)else np.empty((0,store.vocab),dtype=np.int64)

def incremental_peel(store,policy,binary,cap=8,max_rounds=32,shadow=False):
 require(type(store)is SparseBlockBundle and policy in('all','priority')and type(cap)is int and 1<=cap<=32 and type(max_rounds)is int and 1<=max_rounds<=64 and type(shadow)is bool,'bounded incremental policy')
 epoch=store.epoch;directory=dict(store.directory);raw=[q.copy()for q in store.bundles];by=[[]for _ in raw]
 for k,e in sorted(directory.items()):by[e.shard].append(k)
 verified={};attempts={k:0 for k in directory};reports=[];score_rows=0;update_rounds=0;full_rounds=0;matrix_bytes=0;dec=SparseDecrement(store,binary)
 for j,keys in enumerate(by):
  residual=raw[j].astype(np.int32);rem=list(keys);codes={k:store._query_code(k)for k in keys};rejected={k:set()for k in keys};fraction=1. if policy=='all'else .25;rounds=[]
  keys_matrix=np.ascontiguousarray([codes[k]for k in keys],dtype=np.int32).reshape(len(keys),store.blocks);positions={k:i for i,k in enumerate(keys)};scores=full(store,residual,keys_matrix);matrix_bytes=max(matrix_bytes,scores.nbytes+keys_matrix.nbytes);score_rows+=len(keys);full_rounds+=1
  for rnd in range(max_rounds):
   active=[k for k in rem if attempts[k]<min(cap,store.vocab)]
   if not active:break
   ranked=[]
   for k in active:
    row=scores[positions[k]].astype(np.float64);row[list(rejected[k])]=-np.inf;p=int(row.argmax());top=float(row[p]);row[p]=-np.inf;gap=top-float(row.max());ranked.append((k,p,gap,top))
   if policy=='priority':ranked=sorted(ranked,key=lambda z:(-z[2],-z[3],z[0]))[:math.ceil(fraction*len(ranked))]
   confirmed=[]
   for k,p,_,_ in ranked:
    require(p not in rejected[k],'repeat failed proof');attempts[k]+=1;e=directory[k]
    if commitment(k,e.revision,p)==e.commitment:confirmed.append((k,p))
    else:rejected[k].add(p)
   removed=[]
   for k,p in confirmed:
    verified[k]=p;residual=VersionedBundle._checked(store,residual.astype(np.int64)-store._binding_code(codes[k],p).astype(np.int64));removed.append(bind(codes[k],store.book[p],store.width))
   if removed:
    if len(removed)<=store.width//2:
     dec.update(scores,keys_matrix,np.array(removed,dtype=np.int32));update_rounds+=1
    else:scores=full(store,residual,keys_matrix);score_rows+=len(keys);full_rounds+=1
    if shadow:require(np.array_equal(scores,full(store,residual,keys_matrix)),'exact incremental score shadow')
   found={k for k,_ in confirmed};rem=[k for k in rem if k not in found];rounds.append(dict(round=rnd+1,scored=len(active),tested=len(ranked),fraction=fraction,verified=len(confirmed),remaining=len(rem)))
   if policy=='priority':fraction=.25 if found else min(1.,fraction*2)
   if not ranked:break
  expected=raw[j].astype(np.int64)
  for k in keys:
   if k in verified:expected-=store._binding_code(codes[k],verified[k]).astype(np.int64)
  require(np.array_equal(residual,expected),'incremental exact residual');reports.append(dict(shard=j,rounds=rounds,unresolved=len(rem)))
 require(store.epoch==epoch and store.directory==directory and all(np.array_equal(a,b)for a,b in zip(raw,store.bundles)),'stale source window')
 require(all(directory[k].commitment==commitment(k,directory[k].revision,p)for k,p in verified.items())and all(n<=cap for n in attempts.values()),'verification/budget')
 return dict(epoch=epoch,verified=verified,unresolved=set(directory)-set(verified),proof_tests=sum(attempts.values()),score_rows=score_rows,reports=reports,incremental_rounds=update_rounds,full_rounds=full_rounds,matrix_posting_bytes=matrix_bytes+dec.nbytes)
