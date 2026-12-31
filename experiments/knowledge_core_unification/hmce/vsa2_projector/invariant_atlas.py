"""Opt-in learned exact feature invariants, not a continuous geometry or fact store.

Distinct caller-attested sources may produce the same 64D structural code.
That is one geometric point with repeated support, not extra numerical rank.
Source replays and group reuse remain refused. Contrast collision blocks the
candidate; a historical numeric ID is never reassigned. No semantic authority.
"""
from __future__ import annotations
from dataclasses import dataclass,field
from types import MappingProxyType
from hashlib import sha256
import json
import numpy as np
from .experience import Witness,_hex
from .semantic_atlas import _vec,_text,_dump,Refused

VERSION="vsa2.invariant-atlas.v1"
MAX_SOURCES=8192

def _point(x):
    v=_vec(x)
    return tuple(0. if a==0. else a for a in v)

def _key(x):
    return sha256(np.asarray(x,dtype="<f8").tobytes()).hexdigest()

@dataclass(frozen=True)
class InvariantHit:
    status: str
    space: int|None
    support: tuple
    execution_permitted: bool=False

@dataclass(frozen=True)
class InvariantAtlas:
    namespace: str
    context: str
    sensor: str
    minimum: int=2
    # (signature, stable numeric ID, one numerical point), in ID order.
    cells: tuple=()
    # (source SHA, group, phase, signature), append-only.
    records: tuple=()
    revoked: tuple=()
    _index: object=field(init=False,repr=False,compare=False)
    _support: object=field(init=False,repr=False,compare=False)

    def __post_init__(self):
        for v in (self.namespace,self.context,self.sensor):_text(v)
        if type(self.minimum) is not int or not 2<=self.minimum<=64:
            raise ValueError("independent fit/cal group minimum")
        if type(self.cells) is not tuple or type(self.records) is not tuple or len(self.records)>MAX_SOURCES:
            raise ValueError("bounded invariant inventory")
        ids=set();keys=set()
        for idx,c in enumerate(self.cells,1):
            if type(c) is not tuple or len(c)!=3:raise ValueError("cell")
            key,i,point=c
            if (type(i) is not int or i!=idx or key in keys or type(point) is not tuple
                    or point!=_point(point) or _key(point)!=key):
                raise ValueError("stable cell identity or feature pin")
            keys.add(key);ids.add(i)
        sources=set();groups=set()
        for record in self.records:
            if type(record) is not tuple or len(record)!=4:raise ValueError("receipt")
            s,g,p,k=record;_hex(s);_text(g)
            if s in sources or g in groups or p not in ("fit","cal","contrast") or k not in keys:
                raise ValueError("duplicate or foreign evidence")
            sources.add(s);groups.add(g)
        if (type(self.revoked) is not tuple or tuple(sorted(set(self.revoked)))!=self.revoked
                or not set(self.revoked)<=sources):
            raise ValueError("invalid revocation history")
        support={k:[0,0,0] for k in keys};revoked=set(self.revoked)
        for s,g,p,k in self.records:
            if s not in revoked:support[k][("fit","cal","contrast").index(p)]+=1
        object.__setattr__(self,"_index",MappingProxyType({k:(i,x) for k,i,x in self.cells}))
        object.__setattr__(self,"_support",MappingProxyType({k:tuple(v) for k,v in support.items()}))

    def snapshot(self):
        p=dict(version=VERSION,namespace=self.namespace,context=self.context,sensor=self.sensor,
               minimum=self.minimum,cells=self.cells,records=self.records,revoked=self.revoked)
        return _dump(dict(payload=p,sha256=sha256(_dump(p).encode()).hexdigest()))

    def digest(self):return sha256(self.snapshot().encode()).hexdigest()

    @classmethod
    def restore(cls,blob):
        doc=json.loads(blob);p=doc["payload"]
        if p.get("version")!=VERSION or sha256(_dump(p).encode()).hexdigest()!=doc["sha256"]:
            raise Refused("invariant snapshot checksum/version")
        m=cls(p["namespace"],p["context"],p["sensor"],p["minimum"],
              tuple((k,i,tuple(x)) for k,i,x in p["cells"]),
              tuple(tuple(r) for r in p["records"]),tuple(p["revoked"]))
        if m.snapshot()!=_dump(doc):raise Refused("noncanonical invariant snapshot")
        return m

    def acquire(self,fit,cal,contrast,*,expected_digest):
        if self.digest()!=expected_digest:raise Refused("stale invariant generation")
        parts=(fit,cal,contrast)
        if any(type(x) not in (list,tuple) for x in parts) or len(self.records)+sum(map(len,parts))>MAX_SOURCES:
            raise Refused("bounded cohort")
        sources={s for s,g,p,k in self.records};groups={g for s,g,p,k in self.records}
        cells=list(self.cells);points={k:x for k,i,x in cells};records=[];new_points={}
        for phase,rows in zip(("fit","cal","contrast"),parts):
            if any(type(w) is not Witness for w in rows):raise Refused("qualified witness required")
            for w in sorted(rows,key=lambda w:(w.group,w.source_sha)):
                if (type(w) is not Witness or w.context!=self.context or w.sensor!=self.sensor
                        or w.origin!="observed" or w.source_sha in sources or w.group in groups):
                    raise Refused("qualified disjoint raw source and group required")
                sources.add(w.source_sha);groups.add(w.group)
                x=_point(w.point);k=_key(x)
                if k in points and x!=points[k]:raise Refused("feature digest collision")
                if k not in points:
                    points[k]=x;new_points[k]=x
                records.append((w.source_sha,w.group,phase,k))
        for k,x in sorted(new_points.items()):cells.append((k,len(cells)+1,x))
        return InvariantAtlas(self.namespace,self.context,self.sensor,self.minimum,
                              tuple(cells),self.records+tuple(records),self.revoked)

    def revoke(self,raw_source_sha,*,expected_digest):
        if self.digest()!=expected_digest:raise Refused("stale invariant generation")
        if raw_source_sha in self.revoked or raw_source_sha not in {s for s,g,p,k in self.records}:
            raise Refused("unknown or revoked source")
        return InvariantAtlas(self.namespace,self.context,self.sensor,self.minimum,self.cells,self.records,
                              tuple(sorted(self.revoked+(raw_source_sha,))))

    def read(self,point,context,sensor):
        if context!=self.context or sensor!=self.sensor:return InvariantHit("wrong_context",None,(0,0,0))
        x=_point(point);k=_key(x);row=self._index.get(k)
        if row is None or row[1]!=x:return InvariantHit("unknown",None,(0,0,0))
        support=self._support[k]
        # Contrast wins over coincident positive structural codes; no majority
        # vote, no semantic interpretation from an exact feature hash.
        status=("contrast_conflict" if support[2] else "insufficient_support"
                if min(support[:2])<self.minimum else "candidate_only")
        return InvariantHit(status,row[0] if status=="candidate_only" else None,support)
