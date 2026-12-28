"""Research-only immutable hybrid sparse/bitset compiled exact DHT postings."""
from __future__ import annotations
from dataclasses import dataclass
from types import MappingProxyType
import numpy as np
from .posting_dht_scan import build,still_current
from .packed_dht_scan import pack,activity_mask

@dataclass(frozen=True)
class HybridPostingDHT:
    snapshot:object
    postings:tuple
    ids:np.ndarray
    salience:np.ndarray
    dg_sizes:np.ndarray
    payload_bytes:int
    sparse_keys:int
    bitset_keys:int

def compile_index(dht,*,max_bytes=64*1024*1024):
    snap=build(dht,max_posting_bytes=max_bytes);n=len(snap.ids);keys=sparse=dense=0;payload=0;post=[]
    for group in snap.postings:
        p={}
        for key,ids in group:
            keys+=1
            if len(ids)*4<=(n+7)//8:
                a=np.asarray(ids,dtype=np.int32);kind=False;sparse+=1
            else:
                x=np.zeros(n,dtype=np.uint8);x[np.asarray(ids,dtype=np.int64)]=1;a=np.packbits(x,bitorder="little");kind=True;dense+=1
            a.setflags(write=False);p[key]=(kind,a);payload+=a.nbytes
        post.append(MappingProxyType(p))
    ids=np.asarray(snap.ids,dtype=np.int64);sal=np.asarray(snap.salience,dtype=np.float64);dg=np.asarray(snap.dg_sizes,dtype=np.int16)
    for x in (ids,sal,dg):x.setflags(write=False)
    payload+=keys*8+ids.nbytes+sal.nbytes+dg.nbytes
    if payload>max_bytes:raise ValueError("hybrid posting budget exceeded")
    # Keep only source meta, not redundant tuple postings.
    from dataclasses import replace
    meta=replace(snap,postings=(),ids=(),salience=(),dg_sizes=())
    return HybridPostingDHT(meta,tuple(post),ids,sal,dg,payload,sparse,dense)
def retrieve(index,query,top_k=5):
    s=index.snapshot;n=len(index.ids)
    if type(top_k) is not int or top_k<1 or len(query)!=s.n_shards:raise ValueError("invalid index query")
    score=np.zeros(n,dtype=np.float64);hits=np.zeros(n,dtype=np.int16);read=0
    for j,code in enumerate(query):
        pack(code,s.n_blocks,s.block_len);count=np.zeros(n,dtype=np.int16);p=index.postings[j]
        if j==1:
            active=activity_mask(code,s.block_len);keys=[k for k in range(s.n_blocks) if active&(1<<k)]
        else:keys=list(enumerate(code))
        for key in keys:
            post=p.get(key)
            if post is None:continue
            kind,ids=post;read+=ids.nbytes
            if kind:count+=np.unpackbits(ids,count=n,bitorder="little")
            else:count[ids]+=1
        if j==1:
            u=active.bit_count()+index.dg_sizes-count;sim=np.divide(count,u,out=np.zeros(n,dtype=np.float64),where=u>0)
        else:sim=count.astype(np.float64)/s.n_blocks
        ok=sim>=.25;score[ok]+=sim[ok]*(1.+.05*index.salience[ok]);hits[ok]+=1
    ix=np.flatnonzero(hits);order=np.lexsort((index.ids[ix],-score[ix]))[:top_k];ix=ix[order]
    return dict(top_episode_ids=[int(index.ids[i]) for i in ix],top_scores=[round(float(score[i])/s.n_shards,4) for i in ix],top_shard_hits=[int(hits[i]) for i in ix],posting_payload_read=read,execution_permitted=False)

def compile_window(dht,*,max_bytes=64*1024*1024):
    """One strict initial canonical scan then conservative same-owner identity proof."""
    from dataclasses import replace
    from .dht_read_window import _capture,current
    before=_capture(dht,"");index=compile_index(dht,max_bytes=max_bytes)
    receipt=replace(before,receipt_sha256=index.snapshot.receipt_sha256)
    if not current(dht,receipt):raise ValueError("changed native owner during compile")
    return index,receipt

def retrieve_window(dht,index,receipt,queries,top_k=5):
    """Exclusive single-thread read-only batch; no concurrent lock or ABA permit."""
    from .dht_read_window import current
    if receipt.receipt_sha256!=index.snapshot.receipt_sha256 or not current(dht,receipt):raise ValueError("stale native owner window")
    out=[retrieve(index,q,top_k) for q in queries]
    if not current(dht,receipt):raise ValueError("native owner changed during read")
    return out
