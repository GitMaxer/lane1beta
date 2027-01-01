"""A10: source-current nested atlas and atomic local revisions.

A source receipt is an exact capability for this process-local owner. It
does not authenticate an external observer and never permits native execution.
Opaque identity, observed source values, and geometric candidate are different
types. Extra coordinates must arrive as a separate observation, not an inverse
of C64. A revision of base observation retires its dependent extension.
"""
from dataclasses import dataclass
from hashlib import sha256
from secrets import token_hex
from threading import RLock
import numpy as np
from .geometry import Geometry,immutable
from .weighted_spectrum import WeightedGeometry


def _text(x):
    if type(x)is not str or not x or len(x)>1024:raise ValueError("bounded exact identifier")
    return x

def _pin(x):
    if type(x)is not str or len(x)!=64 or any(c not in "0123456789abcdef" for c in x):raise ValueError("exact observation witness digest")
    return x

def _bytes_pin(*parts):
    h=sha256()
    for p in parts:
        if type(p)is str:p=p.encode()
        if type(p)is not bytes:raise ValueError("canonical digest payload")
        h.update(len(p).to_bytes(8,"little"));h.update(p)
    return h.hexdigest()


@dataclass(frozen=True)
class Observation:
    source: str
    witness: str
    values: tuple[float,...]
    def __post_init__(self):
        _text(self.source);_pin(self.witness)
        if type(self.values)is not tuple or not self.values or any(type(v)is not float or not np.isfinite(v) for v in self.values):
            raise ValueError("canonical finite float coordinates")

@dataclass(frozen=True)
class AtlasLease:
    session: str
    identity: str
    revision: int
    chart: str
    source: str
    width: int
    execution_permitted: bool=False

@dataclass(frozen=True,eq=False)
class _Record:
    revision:int
    base:Observation
    extra:Observation|None
    base_c:np.ndarray
    extra_c:np.ndarray|None
    source:str

@dataclass(frozen=True)
class RevisionReceipt:
    identity:str
    old_revision:int
    new_revision:int
    changed_base_planes:int
    protected_base_coordinates:int
    extra_retired:bool
    execution_permitted:bool=False

class SourceAtlas:
    def __init__(self,base,extension):
        if type(base)is not WeightedGeometry or base.base.dimensions!=64 or type(extension)is not Geometry or extension.dimensions!=448 or extension.base_planes!=32:
            raise ValueError("64D weighted base and separate 448D observed extension")
        self._base=base;self._extra=extension;self._chart=_bytes_pin(base.id,extension.id)
        self._session=token_hex(32);self._lock=RLock();self._rows={};self._retired={};self._retired_extra={}

    @property
    def chart(self):return self._chart

    @property
    def base_chart(self):return self._base.id

    def _values(self,obs,geometry):
        if type(obs)is not Observation:raise ValueError("exact observed source type")
        return geometry.coordinates(np.asarray(obs.values,dtype=float))

    def _digest(self,base,extra):
        parts=(base.source,base.witness,np.asarray(base.values,dtype="<f8").tobytes())
        if extra is not None:parts+=("extension",extra.source,extra.witness,np.asarray(extra.values,dtype="<f8").tobytes())
        else:parts+=("no-extension",)
        return _bytes_pin(*parts)

    def _extra_pin(self,extra):
        return None if extra is None else extra.witness

    def _extra_retire_set(self,identity,row,next_extra):
        retired=self._retired_extra.get(identity,frozenset())
        if row.extra is not None:retired=retired|{self._extra_pin(row.extra)}
        if next_extra is not None:
            if type(next_extra)is not Observation:raise ValueError("exact observation")
            if self._extra_pin(next_extra) in retired:raise ValueError("retired extension requires new source qualification")
        return retired

    def _new(self,revision,base,extra,base_c=None):
        x=self._values(base,self._base.base)
        b=immutable(self._base.encode(x) if base_c is None else base_c)
        e=None
        if extra is not None:
            if extra.source==base.source or extra.witness==base.witness:raise ValueError("extension requires a separately identified observation")
            e=immutable(self._extra.encode(self._values(extra,self._extra)))
        return _Record(revision,base,extra,b,e,self._digest(base,extra))

    def register(self,identity,base,*,extra=None):
        identity=_text(identity)
        with self._lock:
            if identity in self._rows or identity in self._retired:raise ValueError("opaque identity already used")
            r=self._new(0,base,extra);self._rows[identity]=r
            return self._lease(identity,r,64)

    def _lease(self,identity,r,width):
        if type(width)is not int or width not in (64,256,512) or (width!=64 and r.extra is None):
            raise ValueError("requested width requires current measured extension")
        return AtlasLease(self._session,identity,r.revision,self._chart,r.source,width)

    def lease(self,identity,width=64):
        identity=_text(identity)
        with self._lock:
            if identity not in self._rows:raise ValueError("unknown or retired identity")
            return self._lease(identity,self._rows[identity],width)

    def _require(self,l):
        if (type(l)is not AtlasLease or type(l.revision)is not int or type(l.width)is not int or
            any(type(x)is not str for x in (l.session,l.identity,l.chart,l.source))or l.execution_permitted is not False):
            raise ValueError("exact current local atlas lease")
        r=self._rows.get(l.identity)
        if r is None or l!=self._lease(l.identity,r,l.width):
            raise ValueError("stale, foreign or mismatched atlas lease")
        return r

    def read(self,lease):
        with self._lock:
            r=self._require(lease)
            # Return immutable arrays; extension cannot change the base prefix.
            if lease.width==64:return r.base_c
            return immutable(np.concatenate((r.base_c,r.extra_c[:lease.width-64])))

    def revise_base(self,lease,observation,*,extra=None):
        """Correct observed base; old extension explicitly retires unless
        a new separately identified source observation is supplied.
        All checks precede publication; old lease remains current on error.
        """
        with self._lock:
            r=self._require(lease)
            old=self._values(r.base,self._base.base);new=self._values(observation,self._base.base)
            mask=self._base.base.support(new-old).repeat(2)
            fresh=self._base.encode(new)
            c=r.base_c.copy();c[mask]=fresh[mask]
            # Exact independent coordinates preserved. Recomputing unchanged
            # coordinates must agree; this is a canonical readback guard.
            if not np.array_equal(c.view("uint64"),fresh.view("uint64")):
                raise ValueError("local revision outside canonical extent")
            retired=self._extra_retire_set(lease.identity,r,extra)
            nxt=self._new(r.revision+1,observation,extra,c)
            self._rows[lease.identity]=nxt;self._retired_extra[lease.identity]=retired
            return self._lease(lease.identity,nxt,64),RevisionReceipt(lease.identity,r.revision,nxt.revision,int(mask.sum()//2),int((~mask).sum()),r.extra is not None)

    def revise_extra(self,lease,extra):
        """Current separately observed extension; base coordinates exact."""
        with self._lock:
            r=self._require(lease)
            retired=self._extra_retire_set(lease.identity,r,extra)
            nxt=self._new(r.revision+1,r.base,extra,r.base_c)
            self._rows[lease.identity]=nxt;self._retired_extra[lease.identity]=retired
            return self._lease(lease.identity,nxt,64)

    def retire(self,lease):
        with self._lock:
            r=self._require(lease);self._retired[lease.identity]=r.revision+1
            del self._rows[lease.identity]
