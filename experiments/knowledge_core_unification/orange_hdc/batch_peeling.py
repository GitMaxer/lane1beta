"""Bounded exact batched candidate scores for verified residual cleanup."""
from __future__ import annotations
import numpy as np
from versioned_bundle import VersionedBundle,commitment,require
from sparse_block_bundle import SparseBlockBundle

def score_batch(store,residual,keycodes):
 require(type(store)in (VersionedBundle,SparseBlockBundle)and len(keycodes)<=64 and len(keycodes)>0,'supported bounded code batch')
 require(store.d*int(np.abs(residual.astype(np.int64)).max())<2**23,'unsafe exact score')
 if type(store)is VersionedBundle:
  x=np.asarray(keycodes,dtype=np.float32)*residual.astype(np.float32)[None,:]
  return x@store.book_float.T
 k=np.asarray(keycodes,dtype=np.int32);pos=(k[:,None,:]+store.book.astype(np.int32)[None,:,:])%store.width
 return residual.reshape(store.blocks,store.width)[np.arange(store.blocks)[None,None,:],pos].sum(axis=-1,dtype=np.int64)

def peel_batch(store,max_rounds=8,chunk=64):
 require(type(store)in(VersionedBundle,SparseBlockBundle)and type(max_rounds)is int and 1<=max_rounds<=64 and type(chunk)is int and 1<=chunk<=64,'bounded verified score batch')
 epoch=store.epoch;directory=dict(store.directory);raw=[q.copy()for q in store.bundles];keys_by=[[]for _ in raw]
 for k,e in sorted(directory.items()):keys_by[e.shard].append(k)
 result={};reports=[]
 for j,ks in enumerate(keys_by):
  residual=raw[j].astype(np.int32);rem=list(ks);key_vectors={k:store._query_code(k)for k in ks};rounds=[]
  for i in range(max_rounds):
   if not rem:break
   confirmed=[]
   for off in range(0,len(rem),chunk):
    batch=rem[off:off+chunk];scores=score_batch(store,residual,[key_vectors[k]for k in batch]);pointers=scores.argmax(axis=1)
    for k,p in zip(batch,pointers):
     e=directory[k];p=int(p)
     if e.commitment==commitment(k,e.revision,p):confirmed.append((k,p))
   for k,p in confirmed:
    require(k not in result,'duplicate cancellation');result[k]=p;residual=VersionedBundle._checked(store,residual.astype(np.int64)-store._binding_code(key_vectors[k],p).astype(np.int64))
   found={k for k,_ in confirmed};rem=[k for k in rem if k not in found];rounds.append(dict(round=i+1,new_verified=len(confirmed),remaining=len(rem)))
   if not found:break
  expected=raw[j].astype(np.int64)
  for k in ks:
   if k in result:expected-=store._binding_code(key_vectors[k],result[k]).astype(np.int64)
  require(np.array_equal(residual,expected),'residual certificate');reports.append(dict(shard=j,initial=len(ks),unresolved=len(rem),rounds=rounds,residual_nonzero=int((residual!=0).sum()),fully_resolved=not rem))
 require(store.epoch==epoch and store.directory==directory and all(np.array_equal(a,b)for a,b in zip(raw,store.bundles)),'store changed during decode')
 require(all(directory[k].commitment==commitment(k,directory[k].revision,p)for k,p in result.items()),'unverified pointer')
 return dict(epoch=epoch,verified=result,reports=reports,unresolved=set(directory)-set(result))
