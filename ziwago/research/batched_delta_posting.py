"""Research-only bounded batched complete DHT scoring over fixed slots.

Exact same shard scores and stable episode tie order. Query dedup is optional
within a verified exclusive immutable owner window, never across mutations.
"""
from __future__ import annotations
import numpy as np
from .delta_posting_dht import DeltaPostingDHT
from .packed_dht_scan import pack,activity_mask

def _chunk(index,queries,top_k):
    d,n,bl=index.geometry;size=index.capacity;Q=len(queries)
    scores=np.zeros((Q,size),dtype=np.float64);hits=np.zeros((Q,size),dtype=np.int16);active=index.ids>=0
    factor=1.+.05*index.sal
    for s in range(d):
        count=np.zeros((Q,size),dtype=np.int16);by_key={};dg=np.zeros(Q,dtype=np.int16)
        for i,q in enumerate(queries):
            code=q[s]
            if s==1:
                a=activity_mask(code,bl);keys=[j for j in range(n) if a&(1<<j)];dg[i]=a.bit_count()
            else:keys=enumerate(code)
            for key in keys:
                if key in index.posts[s]:by_key.setdefault(key,[]).append(i)
        for key,rows in by_key.items():
            entry=index.posts[s][key];rr=np.asarray(rows,dtype=np.int64)
            if index.hybrid:
                kind,values=entry
                if kind:count[rr,:]+=np.unpackbits(values,count=size,bitorder="little")
                else:count[np.ix_(rr,values)]+=1
            else:count[rr,:]+=np.unpackbits(entry,count=size,bitorder="little")
        if s==1:
            union=dg[:,None]+index.dg[None,:]-count
            sim=np.divide(count,union,out=np.zeros((Q,size),dtype=np.float64),where=union>0)
        else:sim=count.astype(np.float64)/n
        ok=(sim>=.25)&active[None,:]
        scores+=np.where(ok,sim*factor[None,:],0.)
        hits+=ok
    out=[]
    for score,hit in zip(scores,hits,strict=True):
        ix=np.flatnonzero(hit);ix=ix[np.lexsort((index.ids[ix],-score[ix]))[:top_k]]
        out.append(dict(top_episode_ids=[int(index.ids[i]) for i in ix],top_scores=[round(float(score[i])/d,4) for i in ix],top_shard_hits=[int(hit[i]) for i in ix],execution_permitted=False))
    return out

def retrieve_batched_window(index,queries,*,top_k=5,chunk=32,max_workspace_bytes=16*1024*1024,deduplicate=False):
    if (type(index) is not DeltaPostingDHT or type(top_k) is not int or top_k<1 or type(chunk) is not int or chunk<1
        or type(max_workspace_bytes) is not int or max_workspace_bytes<1 or not index.fresh()):
        raise ValueError("invalid or stale batched native owner")
    d,n,bl=index.geometry
    # Conservative numerical scratch envelope; Python query/key dictionaries
    # are not included. No persistent query cache across native mutations.
    bound=chunk*index.capacity*64+chunk*d*n*16
    if bound>max_workspace_bytes:raise ValueError("batch numerical workspace exceeds budget")
    normalized=[]
    for q in queries:
        if len(q)!=d:raise ValueError("invalid native query geometry")
        for code in q:pack(code,n,bl)
        normalized.append(tuple(tuple(code) for code in q))
    # Exact tuple equality defines dedup; no hash-only acceptance.
    if deduplicate:
        unique={};mapping=[]
        for q in normalized:
            if q not in unique:unique[q]=len(unique)
            mapping.append(unique[q])
        work=list(unique)
    else:work=normalized;mapping=list(range(len(work)))
    result=[]
    for lo in range(0,len(work),chunk):result.extend(_chunk(index,work[lo:lo+chunk],top_k))
    if not index.fresh():raise ValueError("native owner changed during batched read")
    # Independent result objects even repeated query identities.
    return [{k:list(v) if isinstance(v,list) else v for k,v in result[i].items()} for i in mapping]

def retrieve_deduplicated_window(index,queries,*,top_k=5,max_queries=16384):
    """Scalar exact query dedup on a single authenticated read window."""
    if (type(index) is not DeltaPostingDHT or type(top_k) is not int or top_k<1
        or type(max_queries) is not int or max_queries<1 or not index.fresh()):
        raise ValueError("invalid or stale deduplicated native owner")
    d,n,bl=index.geometry;unique={};mapping=[]
    for q in queries:
        if len(mapping)>=max_queries or len(q)!=d:raise ValueError("query budget/geometry")
        # Validate before normalization to reject bool/float aliases.
        for code in q:pack(code,n,bl)
        key=tuple(tuple(code) for code in q)
        if key not in unique:unique[key]=index.retrieve(key,top_k)
        mapping.append(key)
    if not index.fresh():raise ValueError("native owner changed during deduplicated read")
    return [{k:list(v) if isinstance(v,list) else v for k,v in unique[q].items()} for q in mapping]
