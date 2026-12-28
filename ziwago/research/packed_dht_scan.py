"""V42 exact immutable DHT full-score comparator using packed block codes.

This differs from native approximate LSH candidate/shard selection.
Never returns an execution permit or fabricates live membership.
Only stock native similarity semantics and complete current receipts.
"""
from __future__ import annotations
from dataclasses import dataclass
import heapq,math
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from ziwago.organism.trainer_handoff import data_sha256

def pack(code,n,block_len):
    if len(code)!=n or any(type(v) is not int or not 0<=v<block_len for v in code):
        raise ValueError("invalid native block code")
    bits=max(1,(block_len-1).bit_length())
    return sum(v<<(i*bits) for i,v in enumerate(code))

def matching(a,b,n,bits,mask=None):
    # XOR sets bits for unequal symbols; OR down independently within
    # each field, retaining only the low bit of each n-way field.
    x=a^b
    if mask is None:mask=sum(1<<(i*bits) for i in range(n))
    unequal=x
    for shift in range(1,bits):unequal|=x>>shift
    return n-(unequal&mask).bit_count()

def activity_mask(code,block_len):
    zero=round(.5*(block_len-1))
    return sum(1<<i for i,v in enumerate(code) if v!=(zero+3*i)%block_len)

def _records(dht):
    if (type(dht) is not SBCVSAShardedHippocampus or
        getattr(dht.block_similarity,"__func__",None) is not SBCVSAShardedHippocampus.block_similarity):
        raise ValueError("stock native DHT similarity required")
    n=dht.n_blocks;bl=dht.block_len;expected=set(dht.episodes_vsa)
    if set(dht.episode_slot_codes)!=expected:raise ValueError("missing canonical DHT source")
    for s,shard in enumerate(dht.shard_buckets):
        seen=set()
        for bucket,rows in shard.items():
            for ep,code,sal in rows:
                if dht._current_bucket_entry(s,ep,code,sal):seen.add(ep)
        if seen!=expected:raise ValueError("incomplete current DHT memberships")
    rows=[]
    for ep,(bound,sal) in sorted(dht.episodes_vsa.items()):
        source=dht.episode_slot_codes[ep]
        if (type(ep) is not int or ep<0 or not math.isfinite(sal) or len(source)!=dht.n_shards or len(bound)!=dht.n_shards
                or any(dht.bind(code,dht.role_codes[s])!=bound[s] for s,code in enumerate(source))):
            raise ValueError("invalid canonical DHT identity")
        for code in source:pack(code,n,bl)
        rows.append((ep,source,float(sal)))
    return tuple(rows)

@dataclass(frozen=True)
class PackedDHT:
    n_shards:int
    n_blocks:int
    block_len:int
    receipt_sha256:str
    records:tuple
    def logical_bytes(self):
        # Packed symbol bytes + float64 salience + uint64 ID + DG mask.
        # Python tuple/int object overhead is not included.
        bits=max(1,(self.block_len-1).bit_length())
        return len(self.records)*(self.n_shards*((self.n_blocks*bits+7)//8)+8+8+(self.n_blocks+7)//8)

def build(dht):
    rows=_records(dht);n=dht.n_blocks;bl=dht.block_len
    return PackedDHT(dht.n_shards,n,bl,data_sha256(rows),
        tuple((ep,tuple(pack(code,n,bl) for code in source),activity_mask(source[1],bl) if len(source)>1 else 0,sal) for ep,source,sal in rows))

def still_current(dht,snapshot):
    return (dht.n_shards,dht.n_blocks,dht.block_len)==(snapshot.n_shards,snapshot.n_blocks,snapshot.block_len) and data_sha256(_records(dht))==snapshot.receipt_sha256

def retrieve(snapshot,query,top_k=5):
    if type(top_k) is not int or top_k<1 or len(query)!=snapshot.n_shards:raise ValueError("invalid query")
    n=snapshot.n_blocks;bl=snapshot.block_len;bits=max(1,(bl-1).bit_length())
    mask=sum(1<<(i*bits) for i in range(n))
    q=tuple(pack(c,n,bl) for c in query);a=activity_mask(query[1],bl) if len(query)>1 else 0
    values=[]
    for ep,codes,b,sal in snapshot.records:
        score=0.;hits=0
        for s,(p,c) in enumerate(zip(q,codes)):
            if s==1:
                u=(a|b).bit_count();sim=(a&b).bit_count()/u if u else 0.
            else:sim=matching(p,c,n,bits,mask)/n
            if sim>=.25:score+=sim*(1.+.05*sal);hits+=1
        if hits:values.append((ep,score,hits))
    ranked=heapq.nsmallest(top_k,values,key=lambda x:(-x[1],x[0]))
    return dict(top_episode_ids=[e for e,_,_ in ranked],top_scores=[round(s/snapshot.n_shards,4) for _,s,_ in ranked],top_shard_hits=[h for _,_,h in ranked],execution_permitted=False,
                scored_shard_records=len(snapshot.records)*snapshot.n_shards,receipt_sha256=snapshot.receipt_sha256)

def scalar_oracle(dht,query,top_k=5):
    """Slow exact full current-receipt comparison with native scalar FN."""
    rows=_records(dht);values=[]
    for ep,codes,sal in rows:
        score=0.;hits=0
        for s,(q,c) in enumerate(zip(query,codes)):
            sim=dht.block_similarity(q,c,sparse_activity=s==1)
            if sim>=.25:score+=sim*(1.+.05*sal);hits+=1
        if hits:values.append((ep,score,hits))
    ranked=heapq.nsmallest(top_k,values,key=lambda x:(-x[1],x[0]))
    return dict(top_episode_ids=[e for e,_,_ in ranked],top_scores=[round(s/dht.n_shards,4) for _,s,_ in ranked],top_shard_hits=[h for _,_,h in ranked])
