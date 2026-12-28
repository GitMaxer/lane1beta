"""Immutable byte-address full scoring, exact native scalar semantics.

Detached only. Freshness checked on read-window entry/exit. No
concurrency lock, native write barrier, or live selection permit.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from ziwago.organism.trainer_handoff import data_sha256
from .packed_dht_scan import _records,pack

@dataclass(frozen=True)
class VectorDHT:
    n_shards:int
    n_blocks:int
    block_len:int
    receipt_sha256:str
    ids:np.ndarray
    codes:np.ndarray
    salience:np.ndarray
    def logical_bytes(self):return self.ids.nbytes+self.codes.nbytes+self.salience.nbytes

def frozen_array(values,dtype,shape):
    # bytes owner prevents callers making arrays writable again.
    a=np.asarray(values,dtype=dtype).reshape(shape)
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(shape)

def compile_dht(dht):
    rows=_records(dht);n=len(rows);s=dht.n_shards;b=dht.n_blocks;bl=dht.block_len
    if not 1<=bl<=256:raise ValueError("byte code geometry required")
    if any(ep>=2**63 for ep,_,_ in rows):raise ValueError("bounded native identity required")
    return VectorDHT(s,b,bl,data_sha256(rows),frozen_array([ep for ep,_,_ in rows],np.int64,(n,)),
                     frozen_array([codes for _,codes,_ in rows],np.uint8,(n,s,b)),
                     frozen_array([sal for _,_,sal in rows],np.float64,(n,)))

def current(dht,snapshot):
    return (dht.n_shards,dht.n_blocks,dht.block_len)==(snapshot.n_shards,snapshot.n_blocks,snapshot.block_len) and data_sha256(_records(dht))==snapshot.receipt_sha256

def retrieve(snapshot,query,top_k=5):
    if type(top_k) is not int or top_k<1 or len(query)!=snapshot.n_shards:raise ValueError("invalid query")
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
        else:sim=np.count_nonzero(codes==q[s],axis=1)/n
        valid=sim>=.25
        scores+=np.where(valid,sim*weight,0.);hits+=valid
    candidate=np.flatnonzero(hits)
    # Exact unrounded score ranking; native smaller ID tie first.
    order=np.lexsort((snapshot.ids[candidate],-scores[candidate]))[:top_k]
    ix=candidate[order]
    return dict(top_episode_ids=[int(snapshot.ids[i]) for i in ix],
                top_scores=[round(float(scores[i])/snapshot.n_shards,4) for i in ix],
                top_shard_hits=[int(hits[i]) for i in ix],scored_shard_records=len(snapshot.ids)*snapshot.n_shards,
                receipt_sha256=snapshot.receipt_sha256,execution_permitted=False)
