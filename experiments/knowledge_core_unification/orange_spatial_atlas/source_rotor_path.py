"""A17: current-source topology receipts for 64D temporal rotors.

Declared contiguous observed intervals are separate from Spin endpoints.
A segment correction must address exactly the same interval; arbitrary
splices are not qualified as an observed path. No external authentication.
"""
from dataclasses import dataclass
from hashlib import sha256
from secrets import token_hex
from threading import RLock
import numpy as np
from .temporal_rotor_path import TemporalRotorPath,product
from .compact_rotor_path import pack_path,unpack_path
from .source_atlas import _text,_pin,_bytes_pin
from .geometry import immutable

@dataclass(frozen=True,init=False,eq=False)
class SegmentObservation:
    source:str
    start:int
    count:int
    witness:str
    increments:np.ndarray
    def __init__(self,source,start,witness,increments):
        _text(source);_pin(witness);z=np.asarray(increments,dtype=float)
        if type(start)is not int or start<0 or z.ndim!=2 or z.shape[1]!=3 or not 1<=len(z)<=65535 or not np.isfinite(z).all():raise ValueError("nonempty measured interval")
        object.__setattr__(self,"source",source);object.__setattr__(self,"start",start)
        object.__setattr__(self,"count",len(z));object.__setattr__(self,"witness",witness)
        object.__setattr__(self,"increments",immutable(z))

    @property
    def digest(self):return _bytes_pin(self.source,str(self.start),str(self.count),self.witness,self.increments.tobytes())

@dataclass(frozen=True)
class PathLease:
    session:str
    identity:str
    revision:int
    topology:str
    content:str
    execution_permitted:bool=False

@dataclass(frozen=True)
class SegmentPin:
    source:str
    start:int
    count:int
    witness:str
    digest:str

def _segment(o):
    if type(o)is not SegmentObservation:raise ValueError("exact observation")
    return SegmentPin(o.source,o.start,o.count,o.witness,o.digest)

def _topology(pins):
    if len(pins)!=16 or any(type(p)is not SegmentPin for p in pins):raise ValueError("16 nonempty observed segments")
    if len({p.source for p in pins})!=1 or any(b.start!=a.start+a.count for a,b in zip(pins,pins[1:])):
        raise ValueError("same source contiguous chronological intervals required")
    if sum(p.count for p in pins)>65535 or len({p.witness for p in pins})!=16:raise ValueError("bounded distinct interval witnesses")
    return _bytes_pin(*[f"{p.source}:{p.start}:{p.count}"for p in pins])

@dataclass(frozen=True,eq=False)
class _Path:
    revision:int
    pins:tuple
    path:TemporalRotorPath
    topology:str
    content:str

class SourceRotorSession:
    def __init__(self):
        self._session=token_hex(32);self._lock=RLock();self._rows={};self._retired={};self._tombstones=set()

    def _record(self,revision,pins,path):
        topology=_topology(pins)
        if path.counts!=tuple(p.count for p in pins):raise ValueError("path/count mismatch")
        content=_bytes_pin(topology,*[p.digest for p in pins],path.segments.tobytes())
        return _Path(revision,pins,path,topology,content)

    def _lease(self,identity,row):return PathLease(self._session,identity,row.revision,row.topology,row.content)

    def register(self,identity,observations):
        identity=_text(identity);obs=tuple(observations);pins=tuple(map(_segment,obs));_topology(pins)
        with self._lock:
            if identity in self._rows or identity in self._tombstones:raise ValueError("identity already used")
            path=TemporalRotorPath(np.stack([product(x.increments)for x in obs]),tuple(p.count for p in pins))
            row=self._record(0,pins,path);self._rows[identity]=row
            return self._lease(identity,row)

    def _require(self,l):
        if type(l)is not PathLease or type(l.revision)is not int or any(type(x)is not str for x in (l.session,l.identity,l.topology,l.content))or l.execution_permitted is not False:raise ValueError("exact source lease")
        r=self._rows.get(l.identity)
        if r is None or l!=self._lease(l.identity,r):raise ValueError("stale or foreign source path")
        return r

    def read(self,l,*,packed=False):
        if type(packed)is not bool:raise ValueError("explicit representation")
        with self._lock:
            r=self._require(l)
            return pack_path(r.path)if packed else r.path

    def revise(self,l,index,observation):
        if type(index)is not int or not 0<=index<16:raise ValueError("segment slot")
        p=_segment(observation)
        with self._lock:
            r=self._require(l);old=r.pins[index]
            if (p.source,p.start,p.count)!=(old.source,old.start,old.count):raise ValueError("different source interval is not a correction")
            retired=self._retired.get(l.identity,frozenset())|{old.witness}
            if p.witness in retired:raise ValueError("old witness requires requalification")
            pins=list(r.pins);pins[index]=p;pins=tuple(pins)
            path=r.path.revise_segment(index,observation.increments)
            nxt=self._record(r.revision+1,pins,path)
            self._rows[l.identity]=nxt;self._retired[l.identity]=retired
            return self._lease(l.identity,nxt)

    def retire(self,l):
        with self._lock:
            self._require(l);self._tombstones.add(l.identity);del self._rows[l.identity]
