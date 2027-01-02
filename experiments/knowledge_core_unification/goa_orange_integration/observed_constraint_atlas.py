"""Current observed anchor halfspaces in a temporary local simplex chart."""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import Query,encode
from ..goa_orange.cross_space import RegionSpec,Receipt,_SIMPLEX
from .observed_facet_bounds import FacetRequest,_bounded_name
from .role_refinement import _field
from .region import Region,SourcePin
from .partial_constraint_geometry import partial_membership

@dataclass(frozen=True)
class AnchorComparison:
    near:FacetRequest
    far:FacetRequest
    slack:float=0.

@dataclass(frozen=True)
class ConstraintCandidate:
    anchor:str
    identity:str
    state:int|None
    reason:str
    decisions:tuple
    source:object
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class ObservedConstraintResult:
    namespace:str
    recipe_sha:str
    status:str
    scope_complete:bool
    anchors:tuple
    rows:tuple
    source_calls:int
    source_inspected:int
    source_bytes:int
    pair_checks:int
    dual_calls:int
    pair_evals:int=0
    pair_scratch_bytes:int=0
    execution_permitted:bool=field(default=False,init=False)

def observed_intersection(body,*,namespace,spec,positive,exclusions=(),candidates,
                          mode='independent',max_reads=4096,max_pair_checks=4096,max_dual_calls=256,max_pair_scratch=2<<20):
    if type(body)is not KnowledgeBody or type(spec)is not RegionSpec:raise ValueError('explicit current local chart/owner')
    _bounded_name(namespace)
    if type(positive)is not tuple or not 1<=len(positive)<=16 or type(exclusions)is not tuple or len(exclusions)>8 or any(type(g)is not tuple or not 1<=len(g)<=16 for g in exclusions):raise ValueError('bounded positive/exclusion groups')
    groups=(positive,*exclusions)
    if sum(map(len,groups))>32 or any(type(c)is not AnchorComparison for g in groups for c in g):raise ValueError('bounded explicit anchor comparisons')
    if type(candidates)is not tuple or not 1<=len(candidates)<=256:raise ValueError('bounded explicit candidate inventory')
    if mode not in ('independent','pair','pair_batched','dual')or type(max_reads)is not int or not 1<=max_reads<=4096 or type(max_pair_checks)is not int or not 0<=max_pair_checks<=65536 or type(max_dual_calls)is not int or not 0<=max_dual_calls<=256 or type(max_pair_scratch)is not int or not 0<=max_pair_scratch<=8<<20:
        raise ValueError('bounded source and numerical work cap')
    refs=tuple(r for g in groups for c in g for r in(c.near,c.far))
    all_refs=(*refs,*candidates)
    if any(type(r)is not FacetRequest or type(r.packet)is not bytes for r in all_refs):raise ValueError('typed current anchor request')
    for r in all_refs:_bounded_name(r.anchor);_bounded_name(r.identity)
    if len({r.anchor for r in candidates})!=len(candidates):raise ValueError('unique candidate anchors')
    if sum(len(r.packet)for r in all_refs)>16<<20 or sum(len(p)for p in spec.packets)>16<<20:raise ValueError('aggregate explicit packet cap')
    if any(not isinstance(c.slack,(int,float))or isinstance(c.slack,bool)or not np.isfinite(c.slack)or not 0<=c.slack<=1e3 for g in groups for c in g):raise ValueError('bounded geometric slack')
    scope={Query.parse(p).wire()for p in spec.packets};packets={};role=None;expect={}
    for r in all_refs:
        q=Query.parse(r.packet);p=q.wire()
        if p not in scope or len(q.orientations)!=1 or q.uncertain or (q.scope,q.context,q.time)!=(spec.scope,spec.context,spec.time):raise ValueError('wrong explicit chart scope')
        o=q.orientations[0];rr=(o.predicate,o.from_role,o.to_role)
        if role is not None and role!=rr:raise ValueError('incompatible direction')
        role=rr;e=(r.anchor,r.identity)
        if p in expect and expect[p]!=e:raise ValueError('contradictory canonical expectation')
        expect[p]=e;packets[r]=p
    def ref_wire(r):return r.anchor,r.identity,sha256(packets[r]).hexdigest()
    recipe=sha256(encode(dict(version='goa.observed-constraint.v1',namespace=namespace,chart=spec.key,scope=spec.scope,context=spec.context,time=spec.time,labels=spec.labels,
        groups=[[(ref_wire(c.near),ref_wire(c.far),float(c.slack))for c in g]for g in groups],candidates=[ref_wire(r)for r in candidates]))).hexdigest()
    cache={};proofs={};positions={};rows=[];pair_used=dual_used=pair_actual=pair_peak=0
    def finish(status,complete=False):
        # Raw JSON aliases may refer to exactly one canonical current frame.
        # Preserve its first observed proof once, not duplicate witnesses.
        anchor_proofs={}
        for r in refs:
            if r in proofs:anchor_proofs.setdefault(packets[r],proofs[r])
        return ObservedConstraintResult(namespace,recipe,status,complete,tuple(anchor_proofs.values()),tuple(rows),len(cache),sum(r.frame.inspected for r in cache.values()),sum(len(p)+len(v.frame.wire())for p,v in cache.items()),pair_used,dual_used,pair_actual,pair_peak)
    if body._owner.namespace!=namespace:return finish('foreign_namespace')
    if len(expect)>max_reads:return finish('insufficient_read_budget')
    def current(r):
        p=packets[r]
        if p not in cache:cache[p]=Receipt(p,body.read(p))
        rc=cache[p];return _field(rc.frame,rc,r,spec.labels,spec.key)
    for r in dict.fromkeys(refs):
        v,reason,proof=current(r);proofs[r]=proof
        if reason is not None or not np.isfinite(v).all():return finish('unqualified_constraint_anchor')
        positions[r]=(v@_SIMPLEX).ravel()
    regions=[]
    for group in groups:
        A=[];lo=[];hi=[];pins=[]
        for c in group:
            a,b=positions[c.near],positions[c.far];normal=2*(b-a)
            high=float(b@b-a@a+float(c.slack))
            min_domain=float(np.min(normal.reshape(-1,2)@_SIMPLEX.T,axis=-1).sum())
            # No artificial opposite bound: strict lower than whole domain.
            # If halfspace itself empty, preserve mathematical contradiction
            # as a valid interval below domain, not lo>hi.
            low=min(min_domain-1.,high-1.)
            A.append(normal);lo.append(low);hi.append(high)
            for r in (c.near,c.far):
                pins.append(SourcePin(sha256(packets[r]).hexdigest(),proofs[r].frame_sha))
        regions.append(Region(spec.key,np.asarray(A),np.asarray(lo),np.asarray(hi),tuple(pins)))
    for r in candidates:
        v,why,p=current(r)
        if why is not None:
            rows.append(ConstraintCandidate(r.anchor,r.identity,None,why,(),p));continue
        decisions=[]
        for region in regions:
            method=mode
            if mode in ('pair','pair_batched')and pair_actual>=max_pair_checks:method='independent'
            if mode=='dual' and dual_used>=max_dual_calls:method='independent'
            d=partial_membership(region,v,mode=method,max_pairs=min(28,max_pair_checks-pair_actual),max_pair_scratch=max_pair_scratch)
            pair_used+=d.pair_checks;pair_actual+=d.pair_evals;pair_peak=max(pair_peak,d.pair_scratch_bytes);dual_used+=d.dual_calls;decisions.append(d)
        state=min((decisions[0].state,*(-d.state for d in decisions[1:])))
        rows.append(ConstraintCandidate(r.anchor,r.identity,state,('inside_geometry'if state==1 else 'outside_geometry'if state==-1 else 'ambiguous_geometry'),tuple(decisions),p))
    complete=all(r.state is not None for r in rows)
    return finish('current_explicit_scope'if complete else 'partial_scope',complete)
