"""Pure historical exact resident-row reference inspired by Deep V586.

Supplied immutable original pre-bind codes and saliences only. No native owner,
window freshness, allocator, storage, query injection, answer, loader, or
execution authority. Equal-value snapshots deliberately have equal historical
receipts; they must never be treated as evidence of a current native window.
Packed ordinary-shard symbol matching and DG active-position Jaccard preserve
the V586 raw complete-scan operation order, not native approximate LSH.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import heapq
import math
import re
import struct

# Logical bounds, not Python/allocator process RSS guarantees.
_MAX_RESIDENTS=9600
_MAX_SYMBOLS=4_000_000
_MAX_INDEX_BYTES=64*1024*1024
_MAX_QUERIES=4096
_MAX_HITS=262144
_MAX_SCORE_WORK=8_000_000
_MAX_ID=(1<<63)-1
_PIN=re.compile(r"[0-9a-f]{64}\Z")


def _int(v,lo,hi,name):
    if type(v) is not int or not lo<=v<=hi:
        raise ValueError(f"invalid historical DHT {name}")
    return v


def _pin(v):
    if type(v) is not str or _PIN.fullmatch(v) is None:
        raise ValueError("invalid historical source/snapshot receipt")
    return v


def _codes(c,s,n,bl):
    return (type(c) is tuple and len(c)==s and
            all(type(q) is tuple and len(q)==n and
                all(type(v) is int and 0<=v<bl for v in q) for q in c))


def _pack(code,bits):
    return sum(v<<(i*bits) for i,v in enumerate(code))


def _active(code,bl):
    # Same inactive symbol convention as V586, including odd/even block size.
    zero=round(.5*(bl-1))
    return sum(1<<i for i,v in enumerate(code) if v!=(zero+3*i)%bl)


def _match(a,b,n,bits,mask):
    v=a^b
    u=v
    for shift in range(1,bits):
        u|=v>>shift
    return n-(u&mask).bit_count()


# These hashes bind immutable in-memory diagnostic values only, not a file
# format, source truth, signature, or native owner/epoch.
def _query_sha(snapshot,q):
    h=hashlib.sha256(b"lane.historical-dht.query.v1\0")
    h.update(bytes.fromhex(snapshot))
    for code in q:
        h.update(bytes(code))
    return h.hexdigest()


def _result_sha(snapshot,query,k,hits):
    h=hashlib.sha256(b"lane.historical-dht.result.v1\0")
    h.update(bytes.fromhex(snapshot));h.update(bytes.fromhex(query))
    h.update(struct.pack(">II",k,len(hits)))
    for eid,score,count in hits:
        h.update(struct.pack(">QdI",eid,score,count))
    return h.hexdigest()


@dataclass(frozen=True,slots=True)
class HistoricalLimits:
    max_residents:int=_MAX_RESIDENTS
    max_symbols:int=_MAX_SYMBOLS
    max_index_bytes:int=_MAX_INDEX_BYTES
    max_queries:int=_MAX_QUERIES
    max_hits:int=_MAX_HITS
    max_score_work:int=_MAX_SCORE_WORK

    def __post_init__(self):
        for key,cap in (("max_residents",_MAX_RESIDENTS),("max_symbols",_MAX_SYMBOLS),
                        ("max_index_bytes",_MAX_INDEX_BYTES),("max_queries",_MAX_QUERIES),
                        ("max_hits",_MAX_HITS),("max_score_work",_MAX_SCORE_WORK)):
            _int(getattr(self,key),1,cap,key)


@dataclass(frozen=True,slots=True)
class HistoricalRow:
    episode_id:int
    original_codes:tuple
    salience:float


@dataclass(frozen=True,slots=True)
class HistoricalReceipt:
    snapshot_sha256:str
    source_receipt_sha256:str
    query_sha256:str
    top_k:int
    hits:tuple
    receipt_sha256:str
    historical_only:bool=field(default=True,init=False)
    execution_permitted:bool=field(default=False,init=False)


@dataclass(frozen=True,slots=True)
class HistoricalQueryWindow:
    snapshot_sha256:str
    queries:int
    unique:int
    scored_residents:int
    score_work:int
    receipts:tuple
    historical_only:bool=field(default=True,init=False)
    execution_permitted:bool=field(default=False,init=False)


@dataclass(frozen=True,slots=True,init=False)
class HistoricalExactDHT:
    """Immutable historical complete scan, no native or mutable reference.

    Source rows must be sorted by unique actual numeric episode ID; the
    caller attests source identity, original-code provenance and geometry.
    This class cannot verify that any row was ever native/resident or current.
    """
    source_receipt_sha256:str
    geometry:tuple
    snapshot_sha256:str
    limits:HistoricalLimits
    index_estimate_bytes:int
    _rows:tuple
    _packed:tuple
    _bits:int
    _mask:int

    def __init__(self,rows,*,source_receipt_sha256,shards,blocks,block_len,
                 limits=HistoricalLimits()):
        source=_pin(source_receipt_sha256)
        s=_int(shards,1,4,"shards")
        n=_int(blocks,8,256,"blocks")
        bl=_int(block_len,1,256,"block length")
        if type(limits) is not HistoricalLimits or type(rows) is not tuple or len(rows)>limits.max_residents:
            raise ValueError("historical resident inventory budget")
        count=len(rows)
        bits=max(1,(bl-1).bit_length())
        packed_bytes=(n*bits+7)//8
        # The supplied immutable source tuples are retained, not cloned.
        # This is explicitly a logical packed descriptor estimate.
        estimate=4096+count*(256+s*(64+packed_bytes))
        if count*s*n>limits.max_symbols or estimate>limits.max_index_bytes:
            raise ValueError("historical index/symbol budget")
        previous=-1
        for row in rows:
            if type(row) is not HistoricalRow:
                raise ValueError("noncanonical historical row")
            eid=_int(row.episode_id,0,_MAX_ID,"episode ID")
            if eid<=previous or not _codes(row.original_codes,s,n,bl):
                raise ValueError("historical row order/code geometry")
            if type(row.salience) is not float or not math.isfinite(row.salience):
                raise ValueError("nonfinite/noncanonical historical salience")
            previous=eid

        h=hashlib.sha256(b"lane.historical-dht.snapshot.v1\0")
        h.update(bytes.fromhex(source))
        h.update(struct.pack(">IIII",s,n,bl,count))
        packed=[]
        for row in rows:
            h.update(struct.pack(">Qd",row.episode_id,row.salience))
            for code in row.original_codes:
                h.update(bytes(code))
            packed.append((row.episode_id,row.salience,
                           tuple(_pack(c,bits) for c in row.original_codes),
                           _active(row.original_codes[1],bl) if s>1 else 0))
        for key,value in (
            ("source_receipt_sha256",source),("geometry",(s,n,bl)),
            ("snapshot_sha256",h.hexdigest()),("limits",limits),
            ("index_estimate_bytes",estimate),("_rows",rows),
            ("_packed",tuple(packed)),("_bits",bits),
            ("_mask",sum(1<<(i*bits) for i in range(n)))):
            object.__setattr__(self,key,value)

    @property
    def resident_ids(self):
        """IDs contained in this supplied historical snapshot, not live IDs."""
        return tuple(row.episode_id for row in self._rows)

    def _score(self,q,k):
        s,n,bl=self.geometry
        packed=tuple(_pack(c,self._bits) for c in q)
        qa=_active(q[1],bl) if s>1 else 0
        def candidates():
            for eid,salience,codes,dg in self._packed:
                score=0.;hits=0
                for i,(a,b) in enumerate(zip(packed,codes,strict=True)):
                    if i==1:
                        union=(qa|dg).bit_count()
                        sim=(qa&dg).bit_count()/union if union else 0.
                    else:
                        sim=_match(a,b,n,self._bits,self._mask)/n
                    if sim>=.25:
                        score+=sim*(1.+.05*salience)
                        hits+=1
                if hits:
                    yield (eid,score,hits)
        return tuple(heapq.nsmallest(k,candidates(),key=lambda z:(-z[1],z[0])))

    def query_window(self,queries,*,expected_snapshot_sha256,top_k=5,
                     deduplicate=False):
        if _pin(expected_snapshot_sha256)!=self.snapshot_sha256:
            raise ValueError("wrong historical snapshot")
        lim=self.limits
        k=_int(top_k,1,min(1024,lim.max_hits),"top k")
        s,n,bl=self.geometry
        if (type(deduplicate) is not bool or type(queries) is not tuple or
                not 1<=len(queries)<=lim.max_queries or
                len(queries)*s*n>lim.max_symbols or
                len(queries)*min(k,len(self._rows))>lim.max_hits):
            raise ValueError("historical query/result budget")
        if any(not _codes(q,s,n,bl) for q in queries):
            raise ValueError("noncanonical historical query code")
        distinct=len(set(queries))
        effective=distinct if deduplicate else len(queries)
        # Bound actual joint score work before the first score. Bit work
        # estimate includes each shard and each packed field-shift operation.
        work=effective*len(self._rows)*s*self._bits
        if work>lim.max_score_work:
            raise ValueError("historical joint score work budget")
        cache={};out=[]
        for q in queries:
            if deduplicate and q in cache:
                hits,dig=cache[q]
            else:
                hits=self._score(q,k)
                dig=_query_sha(self.snapshot_sha256,q)
                if deduplicate:
                    cache[q]=(hits,dig)
            out.append(HistoricalReceipt(
                self.snapshot_sha256,self.source_receipt_sha256,dig,k,hits,
                _result_sha(self.snapshot_sha256,dig,k,hits)))
        return HistoricalQueryWindow(self.snapshot_sha256,len(queries),distinct,
                                    effective*len(self._rows),work,tuple(out))

    def query(self,q,*,expected_snapshot_sha256,top_k=5):
        return self.query_window((q,),expected_snapshot_sha256=expected_snapshot_sha256,
                                 top_k=top_k).receipts[0]

    def validate_historical_receipt(self,q,receipt):
        """Respond only to equal historical content, never owner freshness."""
        if (type(receipt) is not HistoricalReceipt or
                receipt.historical_only is not True or receipt.execution_permitted is not False or
                receipt.snapshot_sha256!=self.snapshot_sha256 or
                receipt.source_receipt_sha256!=self.source_receipt_sha256):
            raise ValueError("wrong historical receipt/scope")
        # Compare typed supplied bytes too, not only Python numeric equality
        # (False==0 and -0.0==0.0 would otherwise admit a changed receipt).
        _pin(receipt.query_sha256)
        _pin(receipt.receipt_sha256)
        k=_int(receipt.top_k,1,min(1024,self.limits.max_hits),"top k")
        if (type(receipt.hits) is not tuple or len(receipt.hits)>k or
                any(type(z) is not tuple or len(z)!=3 or
                    type(z[0]) is not int or not 0<=z[0]<=_MAX_ID or
                    type(z[1]) is not float or not math.isfinite(z[1]) or
                    type(z[2]) is not int or not 1<=z[2]<=self.geometry[0]
                    for z in receipt.hits)):
            raise ValueError("noncanonical historical hit receipt")
        if _result_sha(self.snapshot_sha256,receipt.query_sha256,k,receipt.hits)!=receipt.receipt_sha256:
            raise ValueError("altered historical hit bytes")
        if self.query(q,expected_snapshot_sha256=self.snapshot_sha256,top_k=receipt.top_k)!=receipt:
            raise ValueError("altered historical query receipt")
        return True
