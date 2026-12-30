"""Read-only verified residual peeling with bounded fresh proof candidates."""
import numpy as np
from batch_peeling import score_batch
from versioned_bundle import VersionedBundle,commitment,require
from sparse_block_bundle import SparseBlockBundle
MODES=('fresh1','fresh4','adaptive')

def ranked_peel(store,mode,cap=8,max_rounds=16):
 require(type(store)in(VersionedBundle,SparseBlockBundle)and mode in MODES and type(cap)is int and 1<=cap<=32 and type(max_rounds)is int and 1<=max_rounds<=64,'ranked proof budget')
 epoch=store.epoch;directory=dict(store.directory);raw=[q.copy()for q in store.bundles];by=[[]for _ in raw]
 for k,e in sorted(directory.items()):by[e.shard].append(k)
 verified={};attempts={k:0 for k in directory};reports=[]
 for shard,keys in enumerate(by):
  residual=raw[shard].astype(np.int32);rem=list(keys);codes={k:store._query_code(k)for k in keys};rejected={k:set()for k in keys};width=1 if mode!='fresh4'else 4;rounds=[]
  for rnd in range(max_rounds):
   active=[k for k in rem if attempts[k]<min(cap,store.vocab)]
   if not active:break
   confirmed=[];tested=0
   for off in range(0,len(active),64):
    batch=active[off:off+64];s=score_batch(store,residual,[codes[k]for k in batch]);rank=np.argsort(-s,axis=1,kind='stable')
    for k,order in zip(batch,rank):
     used=0;e=directory[k]
     for i in order:
      p=int(i)
      if p in rejected[k]:continue
      if attempts[k]>=min(cap,store.vocab)or used>=width:break
      attempts[k]+=1;tested+=1;used+=1
      if commitment(k,e.revision,p)==e.commitment:confirmed.append((k,p));break
      rejected[k].add(p)
   for k,p in confirmed:
    require(k not in verified,'duplicate verified source');verified[k]=p;residual=VersionedBundle._checked(store,residual.astype(np.int64)-store._binding_code(codes[k],p).astype(np.int64))
   found={k for k,_ in confirmed};rem=[k for k in rem if k not in found];rounds.append(dict(round=rnd+1,width=width,tested=tested,verified=len(confirmed),remaining=len(rem)))
   if mode=='adaptive':width=1 if found else min(4,width*2)
   if not tested:break
  expected=raw[shard].astype(np.int64)
  for k in keys:
   if k in verified:expected-=store._binding_code(codes[k],verified[k]).astype(np.int64)
  require(np.array_equal(residual,expected),'exact residual');reports.append(dict(shard=shard,rounds=rounds,unresolved=len(rem)))
 require(store.epoch==epoch and store.directory==directory and all(np.array_equal(a,b)for a,b in zip(raw,store.bundles)),'stale source window')
 require(all(directory[k].commitment==commitment(k,directory[k].revision,p)for k,p in verified.items())and all(n<=cap for n in attempts.values()),'verification/budget')
 return dict(epoch=epoch,verified=verified,unresolved=set(directory)-set(verified),proof_tests=sum(attempts.values()),max_per_key=max(attempts.values(),default=0),reports=reports)
