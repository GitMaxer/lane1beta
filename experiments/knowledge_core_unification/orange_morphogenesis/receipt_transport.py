"""Exact generation-bound receipt interning for repeated A/B read frames.

This is optional transport, not memory or authority. Table constructed from
the current external-evidence owner, not from inference output. Full wire
roundtrip must match canonical frame bytes. Input observation/Query limits
remain unchanged. Current source owner generation must be supplied by the
receiver, never trusted from the packet alone.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import zlib

from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.contract import decode,encode,require,MAX_READ_BYTES
from ..global_merge.experience_core import ExperienceCore

TAG="$orange_receipt"
MAX_PINS=4096
MAX_TABLE_BYTES=4<<20


def _hex(s):
    return type(s)is str and len(s)==64 and all(c in "0123456789abcdef" for c in s)


def _pin(x):
    return (type(x) in (tuple,list) and len(x)==5 and type(x[0])is str
            and type(x[1])is int and x[1]>=0 and type(x[2])is str
            and _hex(x[3]) and _hex(x[4]))


def _digest(generation,entries):
    return sha256(encode(["orange.receipt-table.v1",generation,entries])).hexdigest()


@dataclass(frozen=True)
class Table:
    generation: str
    entries: tuple
    digest: str

    @classmethod
    def from_body(cls,body,generation):
        require(type(body)is KnowledgeBody and _hex(generation),"explicit owner generation")
        epoch=body._atlas.epoch
        entries=tuple(sorted(_receipt(p) for p,_ in body._active.values()))
        require(len(entries)<=MAX_PINS and len(set(entries))==len(entries)
                and all(_pin(p) for p in entries),"bounded active receipts")
        require(body._atlas.epoch==epoch,"concurrent source update")
        return cls(generation,entries,_digest(generation,entries))

    @classmethod
    def from_core(cls,core):
        require(type(core)is ExperienceCore,"current shared core")
        generation=core.digest();_,body=core.views()
        table=cls.from_body(body,generation)
        require(core.digest()==generation,"source owner changed")
        return table

    def valid(self):
        return (_hex(self.generation) and type(self.entries)is tuple
                and len(self.entries)<=MAX_PINS and all(type(p)is tuple and _pin(p) for p in self.entries)
                and tuple(sorted(set(self.entries)))==self.entries
                and self.digest==_digest(self.generation,self.entries))

    def wire(self):
        require(self.valid(),"invalid receipt table")
        raw=encode(dict(version="orange.receipt-table.v1",generation=self.generation,
                        entries=self.entries,digest=self.digest))
        require(len(raw)<=MAX_TABLE_BYTES,"receipt table byte budget")
        return raw

    @classmethod
    def restore(cls,raw,current_generation):
        d=decode(raw,MAX_TABLE_BYTES)
        require(type(d)is dict and set(d)=={"version","generation","entries","digest"}
                and d["version"]=="orange.receipt-table.v1"
                and d["generation"]==current_generation,"stale/invalid receipt table")
        require(type(d["entries"])is list and len(d["entries"])<=MAX_PINS
                and all(type(p)is list and _pin(p) for p in d["entries"]),"invalid entries")
        t=cls(d["generation"],tuple(map(tuple,d["entries"])),d["digest"])
        require(t.valid() and t.wire()==raw,"noncanonical receipt table")
        return t


def _intern(x,index):
    if type(x)is dict:
        require(TAG not in x,"reserved receipt tag collision")
        return {k:_intern(v,index) for k,v in x.items()}
    if type(x)is list:
        if _pin(x):
            ix=index.get(tuple(x))
            # The current-read codec may not bless historical/foreign proof
            # as a literal current receipt. Historical export uses raw wire.
            require(ix is not None,"source receipt absent from current table")
            return {TAG:ix}
        return [_intern(v,index) for v in x]
    return x


def _expand(x,entries,budget):
    if type(x)is dict:
        if TAG in x:
            require(set(x)=={TAG} and type(x[TAG])is int and 0<=x[TAG]<len(entries),
                    "invalid receipt reference")
            pin=entries[x[TAG]]
            budget[0]-=len(encode(pin))
            require(budget[0]>=0,"expanded receipt byte budget")
            return list(pin)
        return {k:_expand(v,entries,budget) for k,v in x.items()}
    if type(x)is list:
        require(not _pin(x),"literal source receipt forbidden in interned frame")
        return [_expand(v,entries,budget) for v in x]
    return x


def pack(frame,table,*,current_generation):
    require(type(table)is Table and table.valid() and table.generation==current_generation,
            "stale/invalid receipt table")
    obj=decode(frame,MAX_READ_BYTES)
    require(encode(obj)==frame,"canonical generated frame required")
    encoded=_intern(obj,{p:i for i,p in enumerate(table.entries)})
    wire=encode(dict(version="orange.receipt-frame.v1",generation=table.generation,
                     table=table.digest,frame_sha=sha256(frame).hexdigest(),payload=encoded))
    require(len(wire)<=MAX_READ_BYTES,"transport frame budget")
    return wire


def unpack(wire,table,*,current_generation):
    require(type(table)is Table and table.valid() and table.generation==current_generation,
            "stale/invalid receipt table")
    obj=decode(wire,MAX_READ_BYTES)
    require(type(obj)is dict and set(obj)=={"version","generation","table","frame_sha","payload"}
            and obj["version"]=="orange.receipt-frame.v1" and obj["generation"]==table.generation
            and obj["table"]==table.digest and _hex(obj["frame_sha"]),"foreign receipt frame")
    frame=encode(_expand(obj["payload"],table.entries,[MAX_READ_BYTES]))
    require(len(frame)<=MAX_READ_BYTES and sha256(frame).hexdigest()==obj["frame_sha"],
            "receipt frame integrity failure")
    return frame


def pack_core_read(core,table,packet,view64,program,path,**options):
    """Call the actual current core; generation proof is not caller-invented."""
    require(type(core)is ExperienceCore,"current shared source")
    generation=core.digest()
    require(table.generation==generation,"stale receipt table")
    frame=core.read(packet,view64,program,path,**options).wire()
    require(core.digest()==generation,"source owner changed during read")
    return pack(frame,table,current_generation=generation)
