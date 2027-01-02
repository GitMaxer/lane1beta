"""Source-current ranked partial overlap on actual HKB atlas observations.

Map authority is limited to explicit support query paths, not every point
in a local region. FIT/CAL source receipts are preserved; unrelated query
revisions do not rewrite or invalidate supported geometry. Per-point
qualification is separate. Only target overlap coordinates/basis/origin
are returned; unknown target complement is never materialized as a point.
No HKB writes, graph search, native mapping or execution authority.
"""
from __future__ import annotations

from dataclasses import dataclass,field,replace
import numpy as np

from ..hkb.contract import encode,require
from ..hkb.body import KnowledgeBody
from .cross_space import Atlas,Region,_region,_sha,extract,_region_evidence_consistent
from .reduced_rank_interspace import RankMap,select_rank_family,FRACTIONS


def _group_set(a,b,k):
    return {p[2] for r in (a,b)for p in r.point(k).pins}


def coalesce_groups(a,b,anchors):
    """Deduplicate dependence of anchor observations sharing witness groups.

    Union-find here only identifies connected components of shared SOURCE
    receipts. It is not a knowledge graph traversal/search. A group shared
    across two anchors prevents splitting those anchors into independent
    model selection folds, even if their identities differ.
    """
    parent=list(range(len(anchors)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    seen={}
    for i,k in enumerate(anchors):
        for group in sorted(_group_set(a,b,k)):
            if group in seen:
                x,y=root(i),root(seen[group])
                parent[max(x,y)]=min(x,y)
            else:
                seen[group]=i
    return tuple(root(i)for i in range(len(anchors)))


def _support_region(region,anchors):
    # Explicit, fixed typed query paths that actually supported these
    # admitted anchor points at build time. Other region queries are NOT
    # part of the authority or dependency domain of this map.
    wanted={r.packet for k in anchors for r in region.point(k).evidence}
    receipts=tuple(r for r in region.receipts if r.packet in wanted)
    spec=replace(region.spec,packets=tuple(r.packet for r in receipts))
    return _region(spec,receipts)


def _read_subset(region,packets):
    wanted=set(packets)
    receipts=tuple(r for r in region.receipts if r.packet in wanted)
    return _region(replace(region.spec,packets=tuple(r.packet for r in receipts)),receipts)


def _group_weights(g):
    _,idx,count=np.unique(g,return_inverse=True,return_counts=True)
    w=1./count[idx];return w/w.sum()


@dataclass(frozen=True)
class RankedAtlasMap:
    map:RankMap
    source_support:Region
    target_support:Region
    fit_anchors:tuple[str,...]
    validation_anchors:tuple[str,...]
    fit_group_components:tuple[int,...]
    cal_group_components:tuple[int,...]
    ranks:tuple[int,...]
    fractions:tuple[float,...]
    kind:str
    selection:str
    tolerance:float
    min_cal_coverage:float
    min_gain:float
    fit_group_scores:tuple
    cal_overlap_max:float
    cal_overlap_rms:float
    cal_observed_energy_fraction:float
    cal_origin_mean_gain:float
    execution_permitted:bool=field(default=False,init=False)

    @property
    def support_digest(self):
        return _sha(encode(dict(source=self.source_support.digest,target=self.target_support.digest,
                    fit=self.fit_anchors,cal=self.validation_anchors,
                    fit_groups=self.fit_group_components,cal_groups=self.cal_group_components)))

    @property
    def digest(self):
        return _sha(encode(dict(version="goa.ranked-atlas.v2",map=self.map.digest,
             support=self.support_digest,ranks=self.ranks,fractions=self.fractions,
             kind=self.kind,selection=self.selection,tolerance=self.tolerance,
             min_cal_coverage=self.min_cal_coverage,min_gain=self.min_gain,
             fit_group_scores=self.fit_group_scores,cal_overlap_max=self.cal_overlap_max,
             cal_overlap_rms=self.cal_overlap_rms,
             cal_observed_energy_fraction=self.cal_observed_energy_fraction,
             cal_origin_mean_gain=self.cal_origin_mean_gain,execution_permitted=False)))


@dataclass(frozen=True)
class RankedAlignment:
    status:str
    candidate:RankedAtlasMap|None
    fit_components:int=0
    validation_components:int=0
    validation_overlap_max:float|None=None
    validation_coverage:float|None=None
    baseline_gain:float|None=None
    execution_permitted:bool=field(default=False,init=False)


def align_ranked(atlas,source,target,*,fit_anchors,validation_anchors,
                 ranks=(1,2),fractions=FRACTIONS,kind="ridge",selection="best",
                 tolerance=.04,min_cal_coverage=.30,min_gain=.05):
    """Fit rank-limited overlap between explicit same-scope HKB domains.

    Different source and target widths are supported. Fit group components
    and independent CAL group separation are required. CAL validates only
    the rank overlap; actual target complement energy is measured solely
    to deny trivial near-zero support. A FIT target-mean baseline in the
    same overlap provides a useful minimum-gain guard. Unknown complement
    remains unknown even when CAL accepts the overlap.
    """
    require(type(atlas)is Atlas and source!=target,"distinct atlas regions")
    a,b=atlas.region(source),atlas.region(target)
    require(a.spec.scope==b.spec.scope,"same scope")
    require(type(fit_anchors)is tuple and type(validation_anchors)is tuple
        and len(fit_anchors)==len(set(fit_anchors))<=128
        and len(validation_anchors)==len(set(validation_anchors))<=128
        and not set(fit_anchors)&set(validation_anchors)
        and type(ranks)is tuple and 0<len(ranks)<=16
        and all(type(k)is int and 1<=k<=min(a.width,b.width)for k in ranks)
        and len(set(ranks))==len(ranks)
        and selection in ("best","compact")
        and kind in ("ridge","isometry")
        and isinstance(tolerance,(int,float))and np.isfinite(tolerance)and tolerance>0
        and isinstance(min_cal_coverage,(int,float))and 0<min_cal_coverage<=1
        and isinstance(min_gain,(int,float))and 0<=min_gain<1,
        "bounded disjoint rank policy")
    if len(fit_anchors)<3 or len(validation_anchors)<2:
        return RankedAlignment("insufficient_anchors",None)
    union=fit_anchors+validation_anchors
    if not set(union)<=({p.anchor for p in a.points}&{p.anchor for p in b.points}):
        return RankedAlignment("unverified_overlap",None)
    if not _region_evidence_consistent(a,union) or not _region_evidence_consistent(b,union):
        return RankedAlignment("inconsistent_region_evidence",None)
    def all_groups(anchors):
        return set().union(*(_group_set(a,b,k)for k in anchors))
    if all_groups(fit_anchors)&all_groups(validation_anchors):
        return RankedAlignment("nonindependent_validation_groups",None)
    fg=coalesce_groups(a,b,fit_anchors)
    cg=coalesce_groups(a,b,validation_anchors)
    nf,nc=len(set(fg)),len(set(cg))
    if nf<3 or nc<2:
        return RankedAlignment("insufficient_independent_groups",None,nf,nc)
    # Restrict rank choices to those supported by independent FIT components
    # rather than inventing sample rank from repeated sources.
    allowed=tuple(k for k in ranks if k+2<=nf)
    if not allowed:
        return RankedAlignment("insufficient_independent_fit_rank",None,nf,nc)
    sa,sb=_support_region(a,union),_support_region(b,union)
    x,y=(np.asarray([r.point(k).coordinate for k in fit_anchors])for r in (sa,sb))
    selected=select_rank_family(x,y,np.asarray(fg),ranks=allowed,fractions=fractions,kind=kind)
    m=selected.best_rank if selection=="best"else selected.one_se_rank
    if m.effective_rank==0:
        return RankedAlignment("rank_zero_no_overlap",None,nf,nc)
    vx,vy=(np.asarray([r.point(k).coordinate for k in validation_anchors])for r in (sa,sb))
    measured,unknown=m.target_parts(vy)
    error=np.linalg.norm(vx@m.P-measured,axis=1)
    w=_group_weights(cg)
    known_energy=float(w@np.sum(measured**2,axis=1))
    unknown_energy=float(w@np.sum(unknown**2,axis=1))
    total=known_energy+unknown_energy
    coverage=known_energy/total if total>1e-14 else 0.
    # Strong constant target mean estimated from FIT only, projected into
    # the exact same target basis/affine origin. Does not use CAL means.
    mean=_group_weights(fg)@y
    baseline=(mean-m.origin)@m.Q.T
    baseline_error=float(w@np.sum((measured-baseline)**2,axis=1))
    map_error=float(w@(error**2))
    gain=1-map_error/baseline_error if baseline_error>1e-14 else -1.
    diag=dict(validation_overlap_max=float(np.max(error)),validation_coverage=coverage,baseline_gain=gain)
    if coverage<min_cal_coverage:
        return RankedAlignment("insufficient_partial_coverage",None,nf,nc,**diag)
    if float(np.max(error))>tolerance:
        return RankedAlignment("inconsistent_overlap_validation",None,nf,nc,**diag)
    if gain<min_gain:
        return RankedAlignment("no_overlap_gain_over_mean",None,nf,nc,**diag)
    model=RankedAtlasMap(m,sa,sb,fit_anchors,validation_anchors,fg,cg,
              ranks,tuple(map(float,fractions)),kind,selection,float(tolerance),
              float(min_cal_coverage),float(min_gain),selected.fit_group_scores,
              float(np.max(error)),float(np.sqrt(map_error)),coverage,gain)
    return RankedAlignment("partial_overlap_candidate" if m.unknown_target_rank else "full_overlap_candidate",
                           model,nf,nc,**diag)


@dataclass(frozen=True)
class PartialProjection:
    status:str
    anchor:str
    identity:str|None=None
    overlap_coordinates:tuple[float,...]=()
    target_basis:tuple[tuple[float,...],...]=()
    target_origin:tuple[float,...]=()
    unknown_target_rank:int=0
    target_labels:tuple[str,...]=()
    pins:tuple=()
    typed_roles:tuple=()
    atlas_digest:str|None=None
    map_digest:str|None=None
    support_digest:str|None=None
    execution_permitted:bool=field(default=False,init=False)
    # Deliberately no full target-coordinate or mean-filled point field.


@dataclass(frozen=True)
class RankedProjectionBatch:
    status:str
    points:tuple[PartialProjection,...]=()
    hkb_calls:int=0
    hkb_inspected:int=0
    execution_permitted:bool=field(default=False,init=False)


_PREPARED_ISSUER=object()


class PreparedRankedMap:
    """Ephemeral numerical qualification only; never caches factual reads.

    Bound to the exact live HKB owner instance and immutable reconstructed
    map. No serialization or reuse after cold restore. Python in-process
    contract (not a cryptographic capability or native execution grant).
    """
    __slots__=("_body","_map","_digest","_issuer")

    def __init__(self,body,map_,issuer):
        if issuer is not _PREPARED_ISSUER:
            raise TypeError("use prepare_ranked on exact current HKB owner")
        object.__setattr__(self,"_body",body)
        object.__setattr__(self,"_map",map_)
        object.__setattr__(self,"_digest",map_.digest)
        object.__setattr__(self,"_issuer",issuer)

    def __setattr__(self,name,value):
        raise AttributeError("immutable prepared ranked map")

    def __reduce__(self):
        raise TypeError("prepared maps are ephemeral")

    @property
    def map_digest(self):
        return self._digest

    @property
    def execution_permitted(self):
        return False


@dataclass(frozen=True)
class RankedPreparation:
    status:str
    prepared:PreparedRankedMap|None=None
    hkb_calls:int=0
    hkb_inspected:int=0
    execution_permitted:bool=field(default=False,init=False)


def _rebuild(atlas,map_):
    return align_ranked(atlas,map_.source_support.spec.key,map_.target_support.spec.key,
          fit_anchors=map_.fit_anchors,validation_anchors=map_.validation_anchors,
          ranks=map_.ranks,fractions=map_.fractions,kind=map_.kind,selection=map_.selection,
          tolerance=map_.tolerance,min_cal_coverage=map_.min_cal_coverage,min_gain=map_.min_gain)


def prepare_ranked(body,atlas,map_):
    """Exactly qualify current HKB support AND reconstruct FIT/CAL once.

    Subsequent prepared use must still re-read every support and requested
    source-point HKB frame. Only deterministic numerical rank selection can
    be reused; no current-frame/permissions, target facts or predictions
    are cached.
    """
    from ..hkb.body import KnowledgeBody
    require(type(body)is KnowledgeBody and type(atlas)is Atlas and type(map_)is RankedAtlasMap,
            "typed exact current support owner")
    if body._owner.namespace!=atlas.namespace:return RankedPreparation("foreign_atlas_namespace")
    try:
        prior_a=_support_region(atlas.region(map_.source_support.spec.key),
                                map_.fit_anchors+map_.validation_anchors)
        prior_b=_support_region(atlas.region(map_.target_support.spec.key),
                                map_.fit_anchors+map_.validation_anchors)
    except KeyError:
        return RankedPreparation("wrong_support_generation")
    if (prior_a.digest,prior_b.digest)!=(map_.source_support.digest,map_.target_support.digest):
        return RankedPreparation("wrong_support_generation")
    current=extract(body,(prior_a.spec,prior_b.spec))
    ca=current.region(prior_a.spec.key);cb=current.region(prior_b.spec.key)
    if (ca.digest,cb.digest)!=(prior_a.digest,prior_b.digest):
        return RankedPreparation("stale_support_hkb",hkb_calls=current.hkb_calls,
                                 hkb_inspected=current.hkb_inspected)
    check=_rebuild(current,map_)
    if check.candidate is None or check.candidate.digest!=map_.digest:
        return RankedPreparation("unqualified_transform",hkb_calls=current.hkb_calls,
                                 hkb_inspected=current.hkb_inspected)
    # Seal the *reconstructed* map, not the caller's object.
    return RankedPreparation("prepared_numerical_only",
            PreparedRankedMap(body,check.candidate,_PREPARED_ISSUER),current.hkb_calls,
            current.hkb_inspected)


def project_ranked_prepared_current(body,atlas,prepared,anchors):
    """No cached source permission; exact read every time, same owner only."""
    if type(prepared)is not PreparedRankedMap or prepared._issuer is not _PREPARED_ISSUER:
        return RankedProjectionBatch("unqualified_prepared_map")
    if prepared._body is not body:
        return RankedProjectionBatch("foreign_prepared_owner")
    if prepared._map.digest!=prepared._digest:
        return RankedProjectionBatch("unqualified_prepared_map")
    return _project_ranked_current(body,atlas,prepared._map,anchors,prepared=prepared)


def project_ranked_current(body,atlas,map_,anchors):
    """Strict unprepared current read with exact numerical reconstruction."""
    return _project_ranked_current(body,atlas,map_,anchors)


def _project_ranked_current(body,atlas,map_,anchors,*,prepared=None):
    """Revalidate only explicit source paths supporting this map and points.

    A source revision in an unrelated region/query is outside this map's
    declared evidence domain. A support-query frame change stales the
    entire map. A projected-point query change/refusal stales only that
    point; other requested points remain eligible. The selected scope is
    not widened to new observations automatically. Combined HKB reads
    amortized; no held target query needed.
    """
    require(type(body)is KnowledgeBody and type(atlas)is Atlas,"typed current atlas owner")
    if body._owner.namespace!=atlas.namespace:return RankedProjectionBatch("foreign_atlas_namespace")
    req=_projection_request(atlas,map_,anchors)
    if type(req)is RankedProjectionBatch:return req
    current=extract(body,req[-1])
    return _project_ranked_reads(body,atlas,map_,anchors,req,current,prepared=prepared)


def _projection_request(atlas,map_,anchors):
    require(type(atlas)is Atlas and type(map_)is RankedAtlasMap
            and type(anchors)is tuple and 0<len(anchors)<=128
            and len(anchors)==len(set(anchors)), "bounded typed partial map")
    try:
        a=atlas.region(map_.source_support.spec.key)
        b=atlas.region(map_.target_support.spec.key)
        # Reconstruct the support from the caller's current map snapshot.
        prior_a=_support_region(a,map_.fit_anchors+map_.validation_anchors)
        prior_b=_support_region(b,map_.fit_anchors+map_.validation_anchors)
    except KeyError:
        return RankedProjectionBatch("wrong_support_generation")
    if (prior_a.digest,prior_b.digest)!=(map_.source_support.digest,map_.target_support.digest):
        return RankedProjectionBatch("wrong_support_generation")
    requested={}
    packets=set(prior_a.spec.packets)
    for k in anchors:
        try:point=a.point(k)
        except KeyError:continue
        requested[k]=point
        packets.update(r.packet for r in point.evidence)
    # Exact current read scope: support + requested source points. Not all
    # atlas queries, nor any target-held coordinates.
    specs=(replace(a.spec,packets=tuple(sorted(packets))),prior_b.spec)
    return a,b,prior_a,prior_b,requested,specs


def _project_ranked_reads(body,atlas,map_,anchors,req,current,*,prepared=None,numerical_checks=None):
    """Private exact receipt processing; callers read within this same call."""
    a,b,prior_a,prior_b,requested,_=req
    ca=current.region(a.spec.key);cb=current.region(b.spec.key)
    ca_support=_read_subset(ca,prior_a.spec.packets)
    cb_support=_read_subset(cb,prior_b.spec.packets)
    if (ca_support.digest,cb_support.digest)!=(prior_a.digest,prior_b.digest):
        return RankedProjectionBatch("stale_support_hkb",hkb_calls=current.hkb_calls,
                                     hkb_inspected=current.hkb_inspected)
    # Rebuild exact rank/regularization selection and independent CAL.
    support_atlas=Atlas(current.namespace,tuple(sorted((ca_support,cb_support),key=lambda r:r.spec.key)),
                        current.hkb_calls,current.hkb_inspected)
    if prepared is None:
        # Only the numerical result of exact reconstruction may be shared
        # inside one caller-serialized batch. Current support receipts have
        # just matched for THIS request; negative checks share no authority.
        key=(current.namespace,map_.digest,ca_support.digest,cb_support.digest)
        if numerical_checks is not None and key in numerical_checks:
            qualified=numerical_checks[key]
        else:
            check=_rebuild(support_atlas,map_)
            qualified=check.candidate is not None and check.candidate.digest==map_.digest
            if numerical_checks is not None:numerical_checks[key]=qualified
        if not qualified:
            return RankedProjectionBatch("unqualified_transform",hkb_calls=current.hkb_calls,
                                         hkb_inspected=current.hkb_inspected)
    else:
        # Exact support has JUST been independently re-read and matched
        # above. Reuse only the in-process reconstructed immutable map.
        if (type(prepared)is not PreparedRankedMap or prepared._issuer is not _PREPARED_ISSUER
            or prepared._body is not body or prepared._map is not map_
            or prepared._digest!=map_.digest):
            return RankedProjectionBatch("unqualified_prepared_map",hkb_calls=current.hkb_calls,
                                         hkb_inspected=current.hkb_inspected)
    shared_pins={p for r in (ca_support,cb_support)for p in r.pins}
    shared_roles={role for r in (ca_support,cb_support)for point in r.points for role in point.roles}
    m=map_.map;ad,md,sd=atlas.digest,map_.digest,map_.support_digest
    basis=tuple(tuple(map(float,row))for row in m.Q);origin=tuple(map(float,m.origin))
    points=[]
    for k in anchors:
        if k not in requested:
            points.append(PartialProjection("unverified_source_anchor",k));continue
        old=requested[k]
        local=_read_subset(ca,tuple(r.packet for r in old.evidence))
        try:point=local.point(k)
        except KeyError:
            points.append(PartialProjection("stale_projected_point",k));continue
        if point!=old:
            points.append(PartialProjection("stale_projected_point",k));continue
        coords=tuple(map(float,np.asarray(point.coordinate)@m.P))
        pins=tuple(sorted(shared_pins|set(point.pins)))
        roles=tuple(sorted(shared_roles|set(point.roles)))
        points.append(PartialProjection("partial_overlap_candidate"if m.unknown_target_rank else "full_overlap_candidate",
            k,point.identity,coords,basis,origin,m.unknown_target_rank,b.spec.labels,
            pins,roles,ad,md,sd))
    admitted=sum(p.status in ("partial_overlap_candidate","full_overlap_candidate")for p in points)
    status="candidate_only"if admitted==len(points)else "partially_admitted"if admitted else "no_admitted_anchors"
    return RankedProjectionBatch(status,tuple(points),current.hkb_calls,current.hkb_inspected)

@dataclass(frozen=True)
class MultiRankedProjectionBatch:
    results:tuple[RankedProjectionBatch,...]
    hkb_calls:int
    hkb_inspected:int
    serial_equivalent_calls:int
    numerical_rebuilds:int=0
    execution_permitted:bool=field(default=False,init=False)


def project_ranked_many_current(body,atlas,requests,*,reuse_numerical=True):
    """One bounded union read for explicit map/anchor requests on SAME atlas.

    Reconstruct each request's exact separate read region and model using the
    same strict processor as the serial call. Only within-call canonical
    packet reads deduplicate; no persistent source cache, no independent
    witness claim. Per-result counters zero (actual counters at batch level);
    serial_equivalent_calls records original repeated source requests.
    """
    require(type(atlas)is Atlas and type(requests)is tuple and 1<=len(requests)<=16 and
            all(type(v)is tuple and len(v)==2 for v in requests),"bounded explicit ranked map requests")
    require(type(reuse_numerical)is bool and type(body)is KnowledgeBody,"explicit numerical reuse policy/current owner")
    if body._owner.namespace!=atlas.namespace:return MultiRankedProjectionBatch(tuple(RankedProjectionBatch("foreign_atlas_namespace")for _ in requests),0,0,0)
    plans=[];specs={}
    for m,anchors in requests:
        r=_projection_request(atlas,m,anchors);plans.append(r)
        if type(r)is RankedProjectionBatch:continue
        for spec in r[-1]:
            if spec.key in specs:
                old=specs[spec.key]
                require(replace(old,packets=spec.packets)==spec,"same chart spec for current source batch")
                specs[spec.key]=replace(old,packets=tuple(sorted(set(old.packets)|set(spec.packets))))
            else:specs[spec.key]=spec
    if not specs:return MultiRankedProjectionBatch(tuple(plans),0,0,0)
    current=extract(body,tuple(specs.values()))
    out=[];serial=0;rebuilds=0;checks={} if reuse_numerical else None
    for (m,anchors),req in zip(requests,plans,strict=True):
        if type(req)is RankedProjectionBatch:out.append(req);continue
        regions=tuple(_read_subset(current.region(s.key),s.packets)for s in req[-1])
        unique={r.packet:r for x in regions for r in x.receipts}
        local=Atlas(current.namespace,tuple(sorted(regions,key=lambda r:r.spec.key)),len(unique),sum(r.frame.inspected for r in unique.values()))
        result=_project_ranked_reads(body,atlas,m,anchors,req,local,numerical_checks=checks)
        serial+=result.hkb_calls
        if result.status!="stale_support_hkb":rebuilds+=1
        out.append(replace(result,hkb_calls=0,hkb_inspected=0))
    return MultiRankedProjectionBatch(tuple(out),current.hkb_calls,current.hkb_inspected,serial,len(checks)if checks is not None else rebuilds)
