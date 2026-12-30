"""Read-only HDC cleanup with exact source commitments; no guessed cancellation."""
from __future__ import annotations
import numpy as np
from versioned_bundle import VersionedBundle,commitment,code,require

def peel(store,max_rounds=8):
    require(type(store)is VersionedBundle and type(max_rounds)is int and 1<=max_rounds<=64,'bounded bipolar store')
    epoch=store.epoch;directory=dict(store.directory);raw=[q.copy()for q in store.bundles]
    keys_by=[[]for _ in raw]
    for k,e in sorted(directory.items()):keys_by[e.shard].append(k)
    result={};reports=[]
    for j,ks in enumerate(keys_by):
        residual=raw[j].copy();rem=list(ks);key_vectors={k:code(store.seed,k,store.d)for k in ks};rounds=[]
        for i in range(max_rounds):
            if not rem:break
            require(store.d*(int(np.abs(residual.astype(np.int64)).max()))<2**23,'unsafe exact score')
            confirmed=[]
            for k in rem:
                e=directory[k]
                scores=store.book_float@(residual.astype(np.float32)*key_vectors[k].astype(np.float32))
                p=int(scores.argmax())
                if e.commitment==commitment(k,e.revision,p):confirmed.append((k,p))
            for k,p in confirmed:
                require(k not in result,'duplicate cancellation')
                result[k]=p;residual=store._checked(residual.astype(np.int64)-(key_vectors[k]*store.book[p]).astype(np.int64))
            found={k for k,_ in confirmed};rem=[k for k in rem if k not in found]
            rounds.append(dict(round=i+1,new_verified=len(confirmed),remaining=len(rem)))
            if not found:break
        expected=raw[j].astype(np.int64)
        for k in ks:
            if k in result:expected-=(key_vectors[k]*store.book[result[k]]).astype(np.int64)
        require(np.array_equal(residual,expected),'residual certificate')
        reports.append(dict(shard=j,initial=len(ks),unresolved=len(rem),rounds=rounds,residual_nonzero=int((residual!=0).sum()),fully_resolved=not rem))
    require(store.epoch==epoch and store.directory==directory and all(np.array_equal(a,b)for a,b in zip(raw,store.bundles)),'store changed during decode')
    require(all(directory[k].commitment==commitment(k,directory[k].revision,p)for k,p in result.items()),'unverified pointer')
    return dict(epoch=epoch,verified=result,reports=reports,unresolved=set(directory)-set(result))

def exhaustive(store):
    """Same authority commitments, no geometric dependency; cost control."""
    epoch=store.epoch;out={}
    for k,e in store.directory.items():
        matches=[p for p in range(store.vocab)if commitment(k,e.revision,p)==e.commitment]
        require(len(matches)<=1,'ambiguous commitment')
        if matches:out[k]=matches[0]
    require(store.epoch==epoch,'stale sweep')
    return out
