"""Read explicit typed intermediate facet rows; no hidden measurement API.

The caller supplies actual packets, expected intermediate chart scope,
identity/anchor and exact facet subsets. Read current HKB frames; reject
foreign namespace, conflicting/extra/unknown facets and wrong roles.
Distinct coordinates may come from the same observation group, but
groups remain explicit (not extra truth votes). Re-read exact bytes
on every use. No graph search, new facts, or execution authority.
"""
from __future__ import annotations

from dataclasses import dataclass,field
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import Query,require,encode
from .cross_space import Receipt,_coordinate,_sha,RegionSpec
from .observed_span import witness_span_frontier_comparison,project_observed_span,observation_consistency

@dataclass(frozen=True)
class FacetReadRequest:
    packet:bytes
    labels:tuple[str,...]

@dataclass(frozen=True)
class ObservedIntermediateRows:
    namespace:str
    chart:RegionSpec
    expected_anchor:str
    expected_identity:str
    expected_roles:tuple[str,str,str]
    requests:tuple[FacetReadRequest,...]
    receipts:tuple[Receipt,...]
    labels:tuple[str,...]
    coordinates:tuple[int,...]
    values:tuple[float,...]
    blocks:tuple[tuple[int,...],...]
    groups:tuple
    pins:tuple
    _owner:object=field(repr=False,compare=False)
    execution_permitted:bool=field(default=False,init=False)

    def __reduce__(self):raise TypeError("in-process observed row bundle; re-read actual observations")

    @property
    def digest(self):
        return _sha(encode(dict(version="goa.observed-intermediate.v1",namespace=self.namespace,
            chart=(self.chart.key,self.chart.scope,self.chart.context,self.chart.time,self.chart.labels,tuple(_sha(p)for p in self.chart.packets)),
            anchor=self.expected_anchor,identity=self.expected_identity,roles=self.expected_roles,
            requests=[(_sha(r.packet),r.labels)for r in self.requests],
            exact_receipts=[(_sha(r.packet),_sha(r.frame.wire()))for r in self.receipts],
            labels=self.labels,coordinates=self.coordinates,values=self.values,blocks=self.blocks,
            groups=self.groups,pins=self.pins,execution_permitted=False)))

@dataclass(frozen=True)
class RowReadResult:
    status:str
    bundle:ObservedIntermediateRows|None=None
    hkb_calls:int=0
    hkb_inspected:int=0
    packet_bytes:int=0
    frame_bytes:int=0
    execution_permitted:bool=field(default=False,init=False)

def read_observed_rows(body,*,namespace,chart,expected_anchor,expected_identity,expected_roles,requests):
    require(type(body)is KnowledgeBody and type(chart)is RegionSpec and type(namespace)is str
            and type(expected_anchor)is str and type(expected_identity)is str
            and type(expected_roles)is tuple and len(expected_roles)==3
            and type(requests)is tuple and 0<len(requests)<=12 and all(type(r)is FacetReadRequest for r in requests)
            and len({r.packet for r in requests})==len(requests)
            and {r.packet for r in requests}<=set(chart.packets)
            and sum(len(r.packet)for r in requests)<=4<<20,"bounded explicit intermediate read")
    if body._owner.namespace!=namespace:return RowReadResult("foreign_owner_namespace")
    # Validate all explicit query contexts and roles before any read.
    for req in requests:
        require(type(req.labels)is tuple and 0<len(req.labels)==len(set(req.labels))<=len(chart.labels)
                and set(req.labels)<=set(chart.labels),"explicit facet subset")
        q=Query.parse(req.packet)
        if q.wire()!=req.packet or (q.scope,q.context,q.time)!=(chart.scope,chart.context,chart.time)or len(q.orientations)!=1 or q.uncertain:
            return RowReadResult("wrong_intermediate_context")
        o=q.orientations[0]
        if (o.predicate,o.from_role,o.to_role)!=expected_roles:return RowReadResult("wrong_intermediate_roles")
    receipts=tuple(Receipt(r.packet,body.read(r.packet))for r in requests)
    common=dict(hkb_calls=len(receipts),hkb_inspected=sum(r.frame.inspected for r in receipts),
                packet_bytes=sum(len(r.packet)for r in receipts),frame_bytes=sum(len(r.frame.wire())for r in receipts))
    values={}
    for req,receipt in zip(requests,receipts,strict=True):
        f=receipt.frame
        if f.query_sha!=_sha(receipt.packet):return RowReadResult("wrong_intermediate_query_frame",**common)
        if f.status!="observed":return RowReadResult("unverified_intermediate_"+f.status,**common)
        if (f.anchor,f.identity)!=(expected_anchor,expected_identity):return RowReadResult("wrong_intermediate_identity",**common)
        if {v[0]for v in f.facets}!=set(req.labels):return RowReadResult("intermediate_facet_scope_mismatch",**common)
        coord,status=_coordinate(f,req.labels)
        if coord is None:return RowReadResult(status,**common)
        for i,label in enumerate(req.labels):
            v=coord[2*i:2*i+2]
            if label in values and values[label]!=v:return RowReadResult("conflicting_observed_rows",**common)
            values[label]=v
    labels=tuple(l for l in chart.labels if l in values);blocks=tuple((2*chart.labels.index(l),2*chart.labels.index(l)+1)for l in labels)
    coords=tuple(i for block in blocks for i in block);vals=tuple(v for l in labels for v in values[l])
    pins=tuple(sorted({p for r in receipts for p in r.frame.pins}));groups=tuple(sorted({p[2]for p in pins}))
    bundle=ObservedIntermediateRows(namespace,chart,expected_anchor,expected_identity,expected_roles,requests,receipts,
                                    labels,coords,vals,blocks,groups,pins,body._owner)
    return RowReadResult("observed_rows_only",bundle,**common)

@dataclass(frozen=True)
class CurrentObservedSpan:
    status:str
    plan:object|None=None
    projection:object|None=None
    used_observed_coordinates:tuple[int,...]=()
    pins:tuple=()
    observed_bundle_digest:str|None=None
    hkb_calls:int=0
    hkb_inspected:int=0
    packet_bytes:int=0
    frame_bytes:int=0
    execution_permitted:bool=field(default=False,init=False)

def project_with_current_rows(body,bundle,R,W,origin,known_coordinates,*,budget,offset=None):
    """Exact supplied-row span; inferred known_coordinates still candidate.

    This is detached conditional numeric evaluation, not a chain map
    certificate. A full direct observed intermediate read is always a
    stronger independent source of information when available.
    """
    require(type(body)is KnowledgeBody and type(bundle)is ObservedIntermediateRows,"typed observed bundle")
    if body._owner.namespace!=bundle.namespace or body._owner is not bundle._owner:
        return CurrentObservedSpan("foreign_owner_namespace")
    now=read_observed_rows(body,namespace=bundle.namespace,chart=bundle.chart,expected_anchor=bundle.expected_anchor,
        expected_identity=bundle.expected_identity,expected_roles=bundle.expected_roles,requests=bundle.requests)
    common=dict(hkb_calls=now.hkb_calls,hkb_inspected=now.hkb_inspected,packet_bytes=now.packet_bytes,frame_bytes=now.frame_bytes)
    if now.bundle is None:return CurrentObservedSpan(now.status,**common)
    b=now.bundle
    if (b.digest!=bundle.digest or tuple((r.packet,r.frame.wire())for r in b.receipts)!=
            tuple((r.packet,r.frame.wire())for r in bundle.receipts)):
        return CurrentObservedSpan("stale_intermediate_rows",**common)
    a,z=np.asarray(R),np.asarray(W);d=2*len(b.chart.labels)
    if a.ndim!=2 or z.ndim!=2 or a.shape[1]!=d or z.shape[0]!=d:
        return CurrentObservedSpan("wrong_intermediate_coordinate_width",pins=b.pins,observed_bundle_digest=b.digest,**common)
    if len(b.blocks)>12:return CurrentObservedSpan("unsupported_exact_span_block_count",pins=b.pins,observed_bundle_digest=b.digest,**common)
    plan=witness_span_frontier_comparison(R,W,b.blocks,(budget,))[1][0]
    # Already observed contradictory rows cannot be hidden by choosing
    # only a convenient arithmetic subset. This differs from a caller
    # who has supplied fewer actual observations in the first place.
    ok,_,_,_=observation_consistency(R,origin,known_coordinates,b.coordinates,b.values)
    if not ok:return CurrentObservedSpan("observed_candidate_conflict",plan,None,(),b.pins,b.digest,**common)
    vals=dict(zip(b.coordinates,b.values,strict=True))
    obs=tuple(vals[i]for i in plan.coordinate_indices)
    out=project_observed_span(R,W,origin,known_coordinates,plan.coordinate_indices,obs,plan,offset=offset)
    # Exact read dependencies include all supplied rows considered, not
    # artificially reduced pins from selecting an arithmetic subset.
    return CurrentObservedSpan(out.status,plan,out,plan.coordinate_indices,b.pins,b.digest,**common)
