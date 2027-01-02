"""Opt-in candidate-only GOA geometry over current typed NKB pages.

A caller must pause the owner for the duration of a read (NativeKnowledgeCore
has no shared read/write lock). Generation/fingerprint guards detect ordinary
intervening revisions; they are not external source authentication or a
replacement for exclusive native owner access. No page, ZAP, port or native
state mutation and no factual/physical execution authority is returned.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from hashlib import sha256
import json
import numpy as np
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore, HarmonicCode, Page
from ..goa_orange_geometry.geometry import ProductChart
from ..goa_orange_integration.region import SourcePin
from ..goa_orange_integration.transport import Transport


def _text(x):
    if type(x) is not str or not 1<=len(x.encode("utf-8"))<=256 or x.strip()!=x or "\0" in x:
        raise ValueError("bounded exact identifier")
    return x


def _sha(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class PagePin:
    key:str
    zone:int
    revision:int
    payload_sha:str
    event:str
    version:str


def _page_pin(page):
    if type(page) is not Page:raise ValueError("exact current NKB page")
    body=dict(key=page.key,zone=page.zone,revision=page.revision,payload_sha=page.fingerprint,
              event=page.event,protected=page.protected,roles=page.layout.roles,width=page.layout.width)
    return PagePin(page.key,page.zone,page.revision,page.fingerprint,page.event,_sha(body))


@dataclass(frozen=True,eq=False)
class CandidateSnapshot:
    scope:str
    context:str
    chart_id:str
    chart:ProductChart
    owner_revision:int
    owner_sha:str
    pages:tuple[PagePin,...]
    coordinates:bytes # rows ×64 canonical real float32 coordinates
    authority:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

    @property
    def values(self):
        return np.frombuffer(self.coordinates,dtype="<f4").reshape(len(self.pages),64)


@dataclass(frozen=True)
class RankedCandidate:
    page:PagePin
    squared_components:tuple[float,...]
    weighted_squared_distance:float


@dataclass(frozen=True)
class CandidateRanking:
    scope:str
    context:str
    chart_id:str
    owner_revision:int
    owner_sha:str
    query_sha:str
    weights:tuple[float,...]
    candidates:tuple[RankedCandidate,...]
    status:str=field(default="geometry_candidates_only",init=False)
    authority:bool=field(default=False,init=False)
    factual_match_verified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)


@dataclass(frozen=True)
class TransportCandidate:
    source:PagePin
    scope:str
    context:str
    start_chart:str
    end_chart:str
    owner_revision:int
    owner_sha:str
    coordinates:bytes
    status:str=field(default="unqualified_flat_transport_candidate",init=False)
    authority:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

    @property
    def values(self):return np.frombuffer(self.coordinates,dtype="<f8")


class OrangeNKBGeometry:
    """One explicit, paused native owner and named geometry interpretation.

    Snapshot identity is process-local and single-current per adapter. Source
    versions are derived from pages, never supplied by a caller. The chart
    treats existing role vectors as tangent coordinates for this *hypothesis*;
    it is not a calibrated semantic metric. Interactions are not silently
    concatenated into canonical 64D fields.
    """
    def __init__(self,owner,*,scope,context,chart_id,chart):
        if type(owner)is not NativeKnowledgeCore or type(chart)is not ProductChart or chart.dims!=owner.layout.roles:
            raise ValueError("explicit exact NKB owner and matching typed product chart")
        self._owner=owner;self._scope=_text(scope);self._context=_text(context);self._chart_id=_text(chart_id);self._chart=chart
        self._snapshot=None;self._issuer=owner._issuer

    def _generation(self):
        if self._owner._issuer is not self._issuer:raise ValueError("foreign native owner epoch")
        return (self._owner.revision,self._owner.fingerprint())

    def _current(self,s):
        if type(s)is not CandidateSnapshot or s is not self._snapshot:
            raise ValueError("current issued geometry snapshot required")
        if self._generation()!=(s.owner_revision,s.owner_sha):
            raise ValueError("stale NKB geometry snapshot")
        # Public page roster is verified as part of full owner fingerprint.
        return s

    def capture(self):
        rev,sha=self._generation();pages=self._owner.pages
        pins=tuple(_page_pin(p)for p in pages)
        rows=np.stack([np.concatenate(p.code.fields)for p in pages]) if pages else np.empty((0,64),dtype="<f4")
        # Never normalize, project or reinterpret CountSketch interaction
        # regions as another role. Refuse inadmissible curved tangent radius.
        if len(rows):self._chart.validate(rows)
        if self._generation()!=(rev,sha):raise ValueError("NKB changed during geometry capture")
        s=CandidateSnapshot(self._scope,self._context,self._chart_id,self._chart,rev,sha,pins,
                              np.ascontiguousarray(rows,dtype="<f4").tobytes())
        self._snapshot=s
        return s

    def rank(self,s,query,*,weights=(1.,1.,1.),limit=4):
        self._current(s)
        if type(query)is not HarmonicCode or query.layout!=self._owner.layout:
            raise ValueError("explicit same-layout typed query required")
        if type(weights)is not tuple or len(weights)!=3 or any(type(w)not in (int,float) or not np.isfinite(w) or w<=0 for w in weights):
            raise ValueError("fixed context positive role weights")
        if type(limit)is not int or not 1<=limit<=self._owner.capacity:raise ValueError("bounded candidate limit")
        w=np.asarray(weights,dtype=float);w=w/w.sum()
        if not np.isfinite(w).all() or np.any(w<=0):raise ValueError("finite positive normalized metric")
        q=self._chart.validate(np.concatenate(query.fields))
        if s.pages:
            components=self._chart.squared_components(q,s.values)
            distance=components@w
            if not np.isfinite(distance).all():raise ValueError("finite candidate distance")
            order=sorted(range(len(s.pages)),key=lambda i:(float(distance[i]),s.pages[i].key))[:limit]
            rows=tuple(RankedCandidate(s.pages[i],tuple(map(float,components[i])),float(distance[i]))for i in order)
        else:rows=()
        self._current(s)
        return CandidateRanking(s.scope,s.context,s.chart_id,s.owner_revision,s.owner_sha,query.fingerprint,tuple(map(float,w)),rows)

    def source_pins(self,s):
        self._current(s)
        return tuple(SourcePin(p.key,p.version)for p in s.pages)

    def transport_flat(self,s,page_key,path,*,target_chart):
        """One explicit role-local flat route; not a qualified physical action.

        GOA Transport is rigid Euclidean geometry. Refuse any curved factor,
        foreign context, stale/missing source, or cross-role couplings rather
        than accidentally applying a flat route to a mixed product chart.
        """
        self._current(s);_text(page_key)
        if (type(path)is not Transport or type(target_chart)is not ProductChart or
            target_chart.dims!=self._chart.dims or any(self._chart.curvatures) or any(target_chart.curvatures)):
            raise ValueError("flat-only route; mixed curved transport requires independent law")
        if (path.scope,path.context,path.start,path.dim)!=(s.scope,s.context,s.chart_id,64):
            raise ValueError("foreign scope/context/chart route")
        versions={p.key:p.version for p in s.pages};ids={p.key:i for i,p in enumerate(s.pages)}
        if page_key not in ids or not any(p.source==page_key and p.version==versions[page_key]for p in path.pins):
            raise ValueError("route lacks exact current page pin")
        path.qualify(versions)
        offsets=np.cumsum((0,)+s.chart.dims)
        for i in range(3):
            for j in range(3):
                if i!=j and np.any(path.rotation[offsets[i]:offsets[i+1],offsets[j]:offsets[j+1]]!=0):
                    raise ValueError("cross-role mixing not admitted")
        p=s.pages[ids[page_key]];y=target_chart.validate(path.apply(s.values[ids[page_key]],versions=versions))
        self._current(s)
        return TransportCandidate(p,s.scope,s.context,s.chart_id,_text(path.end),s.owner_revision,s.owner_sha,
                                  np.ascontiguousarray(y,dtype="<f8").tobytes())
