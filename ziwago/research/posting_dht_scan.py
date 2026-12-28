"""Research-only exact DHT full search by native symbolic postings."""
from __future__ import annotations
from dataclasses import dataclass
import heapq
import numpy as np
from .packed_dht_scan import _records,pack,activity_mask
from ziwago.organism.trainer_handoff import data_sha256

@dataclass(frozen=True)
class PostingDHT:
    n_shards:int
    n_blocks:int
    block_len:int
    receipt_sha256:str
    ids:tuple
    salience:tuple
    postings:tuple
    dg_sizes:tuple
    logical_bytes:int

def build(dht,*,max_posting_bytes=64*1024*1024):
    rows=_records(dht);d=dht.n_shards;n=dht.n_blocks;bl=dht.block_len;posts=[{} for _ in range(d)];dg=[]
    for i,(_,src,_) in enumerate(rows):
        for s,code in enumerate(src):
            if s==1:
                a=activity_mask(code,bl);dg.append(a.bit_count())
                for j in range(n):
                    if a&(1<<j):posts[s].setdefault(j,[]).append(i)
            else:
                for j,v in enumerate(code):posts[s].setdefault((j,v),[]).append(i)
    count=sum(len(v) for p in posts for v in p.values());keys=sum(len(p) for p in posts)
    logical=count*4+keys*8+len(rows)*18
    if logical>max_posting_bytes:raise ValueError("posting budget exceeded")
    frozen=tuple(tuple((k,tuple(v)) for k,v in sorted(p.items())) for p in posts)
    return PostingDHT(d,n,bl,data_sha256(rows),tuple(r[0] for r in rows),tuple(r[2] for r in rows),frozen,tuple(dg),logical)
def still_current(dht,snapshot):
    return (dht.n_shards,dht.n_blocks,dht.block_len)==(snapshot.n_shards,snapshot.n_blocks,snapshot.block_len) and data_sha256(_records(dht))==snapshot.receipt_sha256
def retrieve(snapshot,query,top_k=5):
    if type(top_k) is not int or top_k<1 or len(query)!=snapshot.n_shards:raise ValueError("invalid posting query")
    n=snapshot.n_blocks;bl=snapshot.block_len;size=len(snapshot.ids);score=np.zeros(size,dtype=np.float64);hits=np.zeros(size,dtype=np.int16);sal=np.asarray(snapshot.salience,dtype=np.float64);read=0
    for s,code in enumerate(query):
        pack(code,n,bl);p=dict(snapshot.postings[s]);count=np.zeros(size,dtype=np.int32)
        if s==1:
            a=activity_mask(code,bl);keys=[j for j in range(n) if a&(1<<j)]
        else:keys=list(enumerate(code))
        for key in keys:
            ids=p.get(key,())
            if ids:count[np.asarray(ids,dtype=np.int64)]+=1;read+=len(ids)
        if s==1:
            union=a.bit_count()+np.asarray(snapshot.dg_sizes,dtype=np.int32)-count
            sim=np.divide(count,union,out=np.zeros(size,dtype=np.float64),where=union>0)
        else:sim=count.astype(np.float64)/n
        accepted=sim>=.25;score[accepted]+=sim[accepted]*(1.+.05*sal[accepted]);hits[accepted]+=1
    ranked=heapq.nsmallest(top_k,((snapshot.ids[i],float(score[i]),int(hits[i])) for i in np.flatnonzero(hits)),key=lambda x:(-x[1],x[0]))
    return dict(top_episode_ids=[e for e,_,_ in ranked],top_scores=[round(s/snapshot.n_shards,4) for _,s,_ in ranked],top_shard_hits=[h for _,_,h in ranked],posting_hits_read=read,execution_permitted=False)
