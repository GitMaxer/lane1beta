"""Research-only tolerant native scalar-quantizer symbol similarity.

Unbind deterministic coordinate offset before measuring LINEAR
quantizer distance. Never wrap min/max saturation as near neighbors.
DG active-set Jaccard preserved; not native LSH or exact full metric.
"""
from __future__ import annotations
import numpy as np
from .packed_dht_scan import pack

def quantizer_values(codes,block_len):
    n=codes.shape[-1]
    return (codes.astype(np.int16)-3*np.arange(n,dtype=np.int16))%block_len

def retrieve(snapshot,query,*,radius=2,top_k=5):
    if type(radius) is not int or not 1<=radius<=8 or type(top_k) is not int or top_k<1 or len(query)!=snapshot.n_shards:
        raise ValueError("invalid bounded soft scan")
    n=snapshot.n_blocks;bl=snapshot.block_len
    for code in query:pack(code,n,bl)
    q=np.asarray(query,dtype=np.uint8);scores=np.zeros(len(snapshot.ids),dtype=np.float64);hits=np.zeros(len(snapshot.ids),dtype=np.int64)
    weight=1.+.05*snapshot.salience
    for s in range(snapshot.n_shards):
        codes=snapshot.codes[:,s,:]
        if s==1:
            inactive=(round(.5*(bl-1))+3*np.arange(n))%bl
            a=q[s]!=inactive;b=codes!=inactive
            union=np.count_nonzero(a|b,axis=1);inter=np.count_nonzero(a&b,axis=1)
            sim=np.divide(inter,union,out=np.zeros(len(codes),dtype=np.float64),where=union!=0)
        else:
            d=np.abs(quantizer_values(codes,bl)-quantizer_values(q[s],bl))
            sim=np.maximum(radius-d,0).sum(axis=1)/(radius*n)
        valid=sim>=.25;scores+=np.where(valid,sim*weight,0.);hits+=valid
    candidate=np.flatnonzero(hits);order=np.lexsort((snapshot.ids[candidate],-scores[candidate]))[:top_k];ix=candidate[order]
    return dict(top_episode_ids=[int(snapshot.ids[i]) for i in ix],
                top_scores=[round(float(scores[i])/snapshot.n_shards,4) for i in ix],
                top_shard_hits=[int(hits[i]) for i in ix],scored_shard_records=len(snapshot.ids)*snapshot.n_shards,
                receipt_sha256=snapshot.receipt_sha256,execution_permitted=False)
