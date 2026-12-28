"""Opt-in bounded immutable archive index for repeated exact guarded restores.

Opening verifies the unchanged archive envelope and component receipts once.
Only immutable bytes, frozen parsed metadata and budgets are retained; every
frame is reconstructed anew by the same reader code with all tensor, resource,
layout, logical decode-work and frame receipt checks. No tensor/state cache.
A prepared handle is caller-owned in-process data, not a trust signature or
protection from deliberate arbitrary Python memory modification.
"""
from __future__ import annotations
from dataclasses import dataclass
from types import MappingProxyType
from . import durable_owner_history as durable
from . import tensor_tree_history as tree
from . import checkpoint_series as series

MAX_BYTES=64*1024*1024;MAX_INDEX_BYTES=24*1024*1024;MAX_INDEX_NODES=1_000_000


def _limit(v,cap):
    if type(v) is not int or not 1<=v<=cap:raise ValueError('prepared archive budget')
    return v


def _raw_index_size(blob,max_index_bytes):
    """Check declared aggregate raw metadata before any index allocation."""
    if len(blob)<durable.HEADER.size:raise ValueError('prepared archive header')
    magic,n,raw_n,t,r=durable.HEADER.unpack_from(blob)
    pos=durable.HEADER.size+n
    if magic!=durable.MAGIC or n<1 or t<tree.HEADER.size or pos+t+r!=len(blob):raise ValueError('prepared archive header')
    magic,tn=tree.HEADER.unpack_from(blob,pos)
    if magic==tree.MAGIC_Z:
        if t<tree.HEADER_Z.size:raise ValueError('prepared tensor header')
        _,tn,traw=tree.HEADER_Z.unpack_from(blob,pos)
        if tree.HEADER_Z.size+tn>t:raise ValueError('prepared tensor header')
    elif magic==tree.MAGIC:
        traw=tn
        if tree.HEADER.size+tn>t:raise ValueError('prepared tensor header')
    else:raise ValueError('prepared tensor header')
    rraw=0
    if r:
        if r<series.HEADER.size:raise ValueError('prepared resource header')
        magic,rraw=series.HEADER.unpack_from(blob,pos+t)
        if magic!=series.MAGIC or series.HEADER.size+rraw>r:raise ValueError('prepared resource header')
    total=raw_n+traw+rraw
    if total>max_index_bytes:raise ValueError('prepared aggregate raw metadata budget')
    return total


class _Freezer:
    def __init__(self,max_nodes):self.nodes=0;self.max_nodes=max_nodes
    def freeze(self,v,depth=0):
        self.nodes+=1
        if self.nodes>self.max_nodes or depth>384:raise ValueError('prepared frozen index structure budget')
        if type(v) is dict:
            # Mapping proxy wraps a new private dict with frozen descendants;
            # none of the mutable parser's dictionaries/lists are retained.
            return MappingProxyType({self.freeze(k,depth+1):self.freeze(x,depth+1) for k,x in v.items()})
        if type(v) in (tuple,list):return tuple(self.freeze(x,depth+1) for x in v)
        if v is None or type(v) in (str,int,float,bool,bytes):return v
        raise ValueError('prepared unsupported index field')


@dataclass(frozen=True,slots=True)
class _FrozenTensorIndex:
    blob:bytes
    records:MappingProxyType
    frames:tuple
    max_decoded_bytes:int
    max_decode_work_bytes:int
    max_nodes:int
    max_tree_depth:int
    _frozen_index=True
    def frame(self,index,*,payload_memo_bytes=0,return_stats=False):return tree.TensorTreeHistoryReader.frame(self,index,payload_memo_bytes=payload_memo_bytes,return_stats=return_stats)


@dataclass(frozen=True,slots=True)
class _FrozenResourceIndex:
    blob:bytes
    entries:tuple
    max_frame_bytes:int
    def frame(self,index):return series.CheckpointSeriesReader.frame(self,index)


@dataclass(frozen=True,slots=True,init=False,eq=False)
class PreparedOwnerArchive:
    scope:str
    archive_sha256:str
    serialized_bytes:int
    raw_index_bytes:int
    index_nodes:int
    max_bytes:int
    max_decoded_bytes:int
    tensor:_FrozenTensorIndex
    resource:_FrozenResourceIndex|None
    frames:tuple

    def __init__(self,blob,scope,expected_sha256,*,max_bytes=MAX_BYTES,max_decoded_bytes=MAX_BYTES,max_index_bytes=MAX_INDEX_BYTES,max_index_nodes=MAX_INDEX_NODES):
        _limit(max_bytes,MAX_BYTES);_limit(max_decoded_bytes,MAX_BYTES);_limit(max_index_bytes,MAX_INDEX_BYTES);_limit(max_index_nodes,MAX_INDEX_NODES)
        if type(blob) is not bytes or len(blob)>max_bytes:raise ValueError('prepared archive bytes')
        raw_size=_raw_index_size(blob,max_index_bytes)
        # Exactly the existing envelope/component/schema verifier, with the
        # same default frame/metadata/decode limits. Additional aggregate
        # bounds only narrow admission; no successful invalid archive path.
        reader=durable.DurableOwnerHistoryReader(blob,scope,expected_sha256,max_bytes=max_bytes,max_decoded_bytes=max_decoded_bytes)
        f=_Freezer(max_index_nodes);t=reader.tensor;r=reader.resource
        try:
            ft=_FrozenTensorIndex(t.blob,f.freeze(t.records),f.freeze(t.frames),t.max_decoded_bytes,t.max_decode_work_bytes,t.max_nodes,t.max_tree_depth)
            fr=None if r is None else _FrozenResourceIndex(r.blob,f.freeze(r.entries),r.max_frame_bytes)
            frames=f.freeze(reader.frames)
        except RecursionError as exc:raise ValueError('prepared frozen index structure budget') from exc
        for k,v in dict(scope=scope,archive_sha256=expected_sha256,serialized_bytes=len(blob),raw_index_bytes=raw_size,index_nodes=f.nodes,max_bytes=max_bytes,max_decoded_bytes=max_decoded_bytes,tensor=ft,resource=fr,frames=frames).items():object.__setattr__(self,k,v)

    def frame(self,index,*,payload_memo_bytes=0):return durable.DurableOwnerHistoryReader.frame(self,index,payload_memo_bytes=payload_memo_bytes)
    def __reduce__(self):raise TypeError('prepared archive index is in-process only')
