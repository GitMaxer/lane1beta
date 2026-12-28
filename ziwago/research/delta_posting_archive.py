"""Portable exact detached DHT posting archive, trusted original receipt.

Archive creation validates actual posting contents against canonical live
native source rows. Restore verifies a caller-held archive hash and exact
canonical live owner values/role geometry/next ID, then binds a fresh receipt.
The archive is never accepted merely because a stale object has equal values.
No live lock, raw-writer or concurrency/ABA guarantee.
"""
from __future__ import annotations
import hashlib,json,struct
import numpy as np
from ziwago.organism.trainer_handoff import data_sha256
from .delta_posting_dht import DeltaPostingDHT
from .packed_dht_scan import _records,activity_mask
from .dht_read_window import _capture,current
HEADER=struct.Struct("<8sI");MAGIC=b"LANEDH01"

def _source(d,rows):
    return data_sha256(((d.n_shards,d.n_blocks,d.block_len,d.shard_capacity),tuple(d.role_codes),d.next_ep_id,rows))

def _slot_check(ix,rows):
    expected={ep:(codes,sal) for ep,codes,sal in rows}
    active=np.flatnonzero(ix.ids>=0)
    if len(active)!=len(rows) or set(map(int,ix.ids[active]))!=set(expected) or len(ix.slots)!=len(rows):raise ValueError("archive resident slots drift")
    for pos in active:
        ep=int(ix.ids[pos]);codes,sal=expected[ep]
        if ix.slots.get(ep)!=pos or ix.sal[pos]!=sal or ix.dg[pos]!=activity_mask(codes[1],ix.geometry[2]).bit_count():raise ValueError("archive native slot metadata drift")
    if np.any(ix.sal[ix.ids<0]) or np.any(ix.dg[ix.ids<0]):raise ValueError("inactive slot metadata drift")

def pack_archive(ix,*,reuse_immutable_receipt=False):
    if type(ix) is not DeltaPostingDHT or not ix.hybrid or not ix.fresh():raise ValueError("current hybrid native index required")
    d=ix.owner;rows=_records(d);next_id=d.next_ep_id;capacity=d.shard_capacity;_slot_check(ix,rows)
    expected=[{} for _ in ix.posts]
    for ep,codes,_ in rows:
        slot=ix.slots[ep]
        for s,key in ix._keys(codes):
            v=expected[s].setdefault(key,np.zeros((ix.capacity+7)//8,dtype=np.uint8));v[slot//8]|=np.uint8(1<<(slot%8))
    # Authenticate only a complete index actually matching native canonical
    # records, including after arbitrary slot reuse, never just current flag.
    for p,q in zip(ix.posts,expected,strict=True):
        if set(p)!=set(q) or any(not np.array_equal(ix._dense(p[k]),q[k]) for k in q):raise ValueError("posting archive content drift")
    meta=dict(geometry=list(ix.geometry),capacity=ix.capacity,source_sha256=_source(d,rows),posts=[])
    chunks=[ix.ids.astype("<i8",copy=False).tobytes(),ix.sal.astype("<f8",copy=False).tobytes(),ix.dg.astype("<i2",copy=False).tobytes()]
    for shard,p in enumerate(ix.posts):
        for key,(kind,arr) in sorted(p.items()):
            if type(kind) is not bool or not isinstance(arr,np.ndarray) or arr.ndim!=1:raise ValueError("invalid posting storage")
            if kind:
                if arr.dtype!=np.uint8 or len(arr)!=(ix.capacity+7)//8:raise ValueError("invalid bitset storage")
                members=np.flatnonzero(np.unpackbits(arr,bitorder="little"))
            else:
                if arr.dtype!=np.int32:raise ValueError("invalid sparse slot storage")
                members=arr
            if not len(members) or np.any(members<0) or np.any(members>=ix.capacity) or (len(members)>1 and np.any(members[1:]<=members[:-1])) or np.any(ix.ids[members]<0):
                raise ValueError("noncanonical posting storage")
            v=arr.astype("u1" if kind else "<i4",copy=False).tobytes()
            meta["posts"].append([shard,key,kind,len(v)]);chunks.append(v)
    raw=json.dumps(meta,separators=(",",":"),sort_keys=True,allow_nan=False).encode()
    if not ix.fresh() or d.next_ep_id!=next_id or d.shard_capacity!=capacity:raise ValueError("native owner changed during archive")
    if not reuse_immutable_receipt and _source(d,_records(d))!=meta["source_sha256"]:raise ValueError("native archive source changed")
    return HEADER.pack(MAGIC,len(raw))+raw+b"".join(chunks)

def restore_archive(d,blob,expected_sha256,*,max_bytes=64*1024*1024,reuse_immutable_receipt=False):
    if type(blob) is not bytes or type(max_bytes) is not int or len(blob)>max_bytes or len(blob)<HEADER.size or hashlib.sha256(blob).hexdigest()!=expected_sha256:raise ValueError("archive integrity mismatch")
    magic,n=HEADER.unpack_from(blob)
    if magic!=MAGIC or n>len(blob)-HEADER.size:raise ValueError("invalid archive header")
    try:m=json.loads(blob[HEADER.size:HEADER.size+n])
    except (ValueError,TypeError) as e:raise ValueError("invalid archive metadata") from e
    rows=_records(d);geom=(d.n_shards,d.n_blocks,d.block_len);cap=m.get("capacity");next_id=d.next_ep_id;native_capacity=d.shard_capacity
    if (m.get("geometry")!=list(geom) or type(cap) is not int or not len(rows)<=cap<=d.shard_capacity or cap<1 or m.get("source_sha256")!=_source(d,rows) or type(m.get("posts")) is not list):raise ValueError("archive native source mismatch")
    pre_receipt=_capture(d,data_sha256(rows))
    if not current(d,pre_receipt):raise ValueError("native owner changed before decoding")
    pos=HEADER.size+n
    def read(dt,count):
        nonlocal pos
        size=np.dtype(dt).itemsize*count
        if type(count) is not int or count<0 or pos+size>len(blob):raise ValueError("truncated posting")
        a=np.frombuffer(blob,dtype=dt,count=count,offset=pos).copy();pos+=size;return a
    ix=object.__new__(DeltaPostingDHT);ix.owner=d;ix.geometry=geom;ix.capacity=cap;ix.max_bytes=max_bytes;ix.hybrid=True;ix.reuse_immutable_receipt=True;ix.ids=read("<i8",cap);ix.sal=read("<f8",cap);ix.dg=read("<i2",cap)
    if np.any(ix.ids< -1):raise ValueError("invalid inactive slot")
    ix.slots={int(ep):i for i,ep in enumerate(ix.ids) if ep>=0};_slot_check(ix,rows)
    ix.posts=[{} for _ in range(geom[0])]
    for item in m["posts"]:
        if type(item) is not list or len(item)!=4:raise ValueError("invalid posting metadata")
        s,key,kind,length=item
        if type(s) is not int or not 0<=s<geom[0] or type(kind) is not bool or type(length) is not int or length<1:raise ValueError("invalid posting metadata")
        if s==1:
            if type(key) is not int or not 0<=key<geom[1]:raise ValueError("invalid DG posting key")
        else:
            if type(key) is not list or len(key)!=2 or any(type(v) is not int for v in key) or not 0<=key[0]<geom[1] or not 0<=key[1]<geom[2]:raise ValueError("invalid symbol posting key")
            key=tuple(key)
        if key in ix.posts[s]:raise ValueError("duplicate posting")
        if kind:
            if length!=(cap+7)//8:raise ValueError("invalid bitset length")
            a=read("u1",length);slots=np.flatnonzero(np.unpackbits(a,bitorder="little"))
        else:
            if length%4:raise ValueError("invalid sparse length")
            a=read("<i4",length//4);slots=a
        if len(slots)==0 or np.any(slots<0) or np.any(slots>=cap) or (len(slots)>1 and np.any(slots[1:]<=slots[:-1])) or np.any(ix.ids[slots]<0):raise ValueError("invalid posting membership")
        ix.posts[s][key]=(kind,a)
    if pos!=len(blob) or ix.storage()>max_bytes:raise ValueError("archive trailing payload/budget")
    ix.receipt=pre_receipt;ix.updates=0
    if not current(d,ix.receipt) or d.next_ep_id!=next_id or d.shard_capacity!=native_capacity:raise ValueError("native owner changed during restore")
    if not reuse_immutable_receipt and _source(d,_records(d))!=m["source_sha256"]:raise ValueError("native restore source changed")
    return ix
