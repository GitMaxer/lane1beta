"""Confidence ranks source *proof work*, never grants source authority."""
import math
import numpy as np
from batch_peeling import score_batch
from versioned_bundle import VersionedBundle,commitment,require
from sparse_block_bundle import SparseBlockBundle

def priority_peel(store,policy,cap=8,max_rounds=32):
 require(type(store)in(VersionedBundle,SparseBlockBundle)and policy in('all','priority')and type(cap)is int and 1<=cap<=32 and type(max_rounds)is int and 1<=max_rounds<=64,'bounded priority proof search')
 epoch=store.epoch;directory=dict(store.directory);raw=[q.copy()for q in store.bundles];by=[[]for _ in raw]
 for k,e in sorted(directory.items()):by[e.shard].append(k)
 verified={};attempts={k:0 for k in directory};reports=[];score_rows=0
 for j,keys in enumerate(by):
  residual=raw[j].astype(np.int32);rem=list(keys);codes={k:store._query_code(k)for k in keys};rejected={k:set()for k in keys};fraction=1. if policy=='all'else .25;rounds=[]
  for rnd in range(max_rounds):
   active=[k for k in rem if attempts[k]<min(cap,store.vocab)]
   if not active:break
   ranked=[];score_rows+=len(active)
   for off in range(0,len(active),64):
    batch=active[off:off+64];s=score_batch(store,residual,[codes[k]for k in batch]).astype(np.float64)
    for k,row in zip(batch,s):
     row[list(rejected[k])]=-np.inf;p=int(row.argmax());top=float(row[p]);row[p]=-np.inf;gap=top-float(row.max())
     ranked.append((k,p,gap,top))
   if policy=='priority':ranked=sorted(ranked,key=lambda z:(-z[2],-z[3],z[0]))[:math.ceil(fraction*len(ranked))]
   confirmed=[]
   for k,p,_,_ in ranked:
    require(p not in rejected[k],'repeat failed proof');attempts[k]+=1;e=directory[k]
    if commitment(k,e.revision,p)==e.commitment:confirmed.append((k,p))
    else:rejected[k].add(p)
   for k,p in confirmed:
    verified[k]=p;residual=VersionedBundle._checked(store,residual.astype(np.int64)-store._binding_code(codes[k],p).astype(np.int64))
   found={k for k,_ in confirmed};rem=[k for k in rem if k not in found];rounds.append(dict(round=rnd+1,scored=len(active),tested=len(ranked),fraction=fraction,verified=len(confirmed),remaining=len(rem)))
   if policy=='priority':fraction=.25 if found else min(1.,fraction*2)
   if not ranked:break
  expected=raw[j].astype(np.int64)
  for k in keys:
   if k in verified:expected-=store._binding_code(codes[k],verified[k]).astype(np.int64)
  require(np.array_equal(residual,expected),'priority exact residual');reports.append(dict(shard=j,rounds=rounds,unresolved=len(rem)))
 require(store.epoch==epoch and store.directory==directory and all(np.array_equal(a,b)for a,b in zip(raw,store.bundles)),'stale source window')
 require(all(directory[k].commitment==commitment(k,directory[k].revision,p)for k,p in verified.items()) and all(n<=cap for n in attempts.values()),'verification/budget')
 return dict(epoch=epoch,verified=verified,unresolved=set(directory)-set(verified),proof_tests=sum(attempts.values()),score_rows=score_rows,reports=reports)
