"""Research-only conservative partial-shard upper bound for complete native top-k.

Exact final raw native scores/hits are computed in canonical shard order on
each admitted candidate. Strict upper-bound pruning only; equal score ties
remain evaluated. No approximate LSH substitution or runtime permit.
"""
from __future__ import annotations
import numpy as np
from .delta_posting_dht import DeltaPostingDHT
from .packed_dht_scan import pack,activity_mask

def _prefix(index,q,shards):
    d,n,bl=index.geometry;size=index.capacity;factor=1.+.05*index.sal;scores=np.zeros(size,dtype=np.float64)
    for s in shards:
        code=q[s];count=np.zeros(size,dtype=np.int16)
        if s==1:
            a=activity_mask(code,bl);keys=[j for j in range(n) if a&(1<<j)]
        else:keys=enumerate(code)
        for key in keys:
            post=index.posts[s].get(key)
            if post is None:continue
            if index.hybrid:
                kind,values=post
                if kind:count+=np.unpackbits(values,count=size,bitorder="little")
                else:count[values]+=1
            else:count+=np.unpackbits(post,count=size,bitorder="little")
        if s==1:
            union=a.bit_count()+index.dg-count;sim=np.divide(count,union,out=np.zeros(size,dtype=np.float64),where=union>0)
        else:sim=count.astype(np.float64)/n
        ok=(sim>=.25)&(index.ids>=0);scores[ok]+=sim[ok]*factor[ok]
    # At most one similarity in [0,1] per unfinished shard. If factor
    # negative the maximum addition is 0. Conservative double rounding margin
    # for bounded shard count (does not round away true tie).
    upper=scores+(d-len(shards))*np.maximum(factor,0.)
    upper+=2.**-44*(1+np.abs(scores)+d*np.abs(factor))
    if not np.isfinite(upper).all():raise ValueError("unsupported nonfinite score bound")
    return upper

def retrieve_certified_window(index,queries,*,prefix_count=2,top_k=5,shard_order=None):
    if type(index) is not DeltaPostingDHT or type(top_k) is not int or top_k<1 or type(prefix_count) is not int or not index.fresh():raise ValueError("invalid native read window")
    d,n,bl=index.geometry
    if not 1<=prefix_count<d:raise ValueError("invalid prefix count")
    order=tuple(range(d)) if shard_order is None else tuple(shard_order)
    if len(order)!=d or set(order)!=set(range(d)) or any(type(s) is not int for s in order):raise ValueError("invalid source shard order")
    rows={eid:(src,live[1]) for eid,live,src in index.receipt.entries};out=[];receipts=[]
    for q in queries:
        if len(q)!=d:raise ValueError("invalid native query geometry")
        for code in q:pack(code,n,bl)
        upper=_prefix(index,q,order[:prefix_count]);active=np.flatnonzero(index.ids>=0)
        active=active[np.lexsort((index.ids[active],-upper[active]))];best=[];evaluated=0;last_pruned=None
        for slot in active:
            if len(best)>=top_k and float(upper[slot])<best[-1][1]:
                last_pruned=float(upper[slot]);break
            ep=int(index.ids[slot]);codes,sal=rows[ep];score=0.;hits=0
            for s,(p,c) in enumerate(zip(q,codes,strict=True)):
                similarity=index.owner.block_similarity(p,c,sparse_activity=s==1)
                if similarity>=.25:score+=similarity*(1.+.05*sal);hits+=1
            evaluated+=1
            if hits:
                best.append((ep,score,hits));best=sorted(best,key=lambda r:(-r[1],r[0]))[:top_k]
        out.append(dict(top_episode_ids=[e for e,s,h in best],top_scores=[round(s/d,4) for e,s,h in best],top_shard_hits=[h for e,s,h in best],execution_permitted=False))
        receipts.append(dict(evaluated=evaluated,residents=len(active),pruned=len(active)-evaluated,prefix_count=prefix_count,strict_prune_upper=last_pruned,kth_score=best[-1][1] if len(best)>=top_k else None,execution_permitted=False))
    if not index.fresh():raise ValueError("native owner changed during certified read")
    return out,receipts
