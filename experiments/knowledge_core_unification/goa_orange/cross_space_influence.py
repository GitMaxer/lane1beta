"""Source-current reliability certificate for a ranked local HKB chart.

Recheck the original ranked projection (its support and requested query)
plus separate independent influence-CAL frames on every use. Numerical
leave-group influence is not witness truth, a source vote or a new fact.
No source weights/deletions, no HKB writes, no graph search. No native
execution permission, no reconstructed target complement. This module
uses existing cross_space_ranked public read API unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass,field,asdict
import numpy as np
from ..hkb.contract import encode,require
from .cross_space import Atlas,RegionSpec,extract,_sha
from .cross_space_ranked import RankedAtlasMap,coalesce_groups,project_ranked_current
from .reduced_rank_interspace import fit_family
from .chart_influence import ReliabilityGate,calibrate_gate
from .exact_scope import owner_matches,point_manifest,exact_atlas_equal,exact_atlas_sha

@dataclass(frozen=True)
class RankedInfluence:
    base_map:object
    folds:tuple
    direction_support:tuple[float,...]
    span_support:float
    fit_group_count:int
    execution_permitted:bool=field(default=False,init=False)

    def scores(self,X):
        x=np.asarray(X,dtype=float);m=self.base_map;z0=x@m.P
        # Numerical mapping coefficients in the base target row-space.
        # This is not a full target point or a measured complement.
        z=[]
        for f in self.folds:
            z.append((x@f.P)@(f.Q@m.Q.T)+(f.origin-m.origin)@m.Q.T)
        delta=np.stack(z)-z0[None,:,:]
        spread=np.sqrt((len(z)-1)/len(z)*np.sum(delta**2,axis=0))
        return np.linalg.norm(spread,axis=1),spread

def retained_support(base_q,fold_qs):
    """Minimum base-axis and worst principal support across fold rowspaces."""
    covered=[];span=[]
    for q in fold_qs:
        cross=base_q@q.T;retained=cross@cross.T
        covered.append(np.diag(retained))
        span.append(float(np.linalg.eigvalsh(retained)[0])if len(base_q)else 0.)
    return (tuple(map(float,np.clip(np.min(covered,axis=0),0.,1.))),
            float(np.clip(min(span),0.,1.)))

def build_rank_influence(m):
    require(type(m)is RankedAtlasMap,"typed ranked map")
    X,Y=(np.asarray([r.point(k).coordinate for k in m.fit_anchors],float)
         for r in (m.source_support,m.target_support))
    g=np.asarray(m.fit_group_components);unique=sorted(set(g))
    require(len(unique)>=5,"at least five independent FIT support groups")
    folds=[];base=m.map
    for u in unique:
        keep=g!=u
        # One deleted group also reduces independent rank capacity.
        # A repeated row cannot stand in for the missing support group.
        k=min(base.requested_rank,len(unique)-3)
        f=fit_family(X[keep],Y[keep],g[keep],ranks=(k,),
                     fractions=(base.fraction,),kind=base.kind)[k,base.fraction]
        folds.append(f)
    directions,span=retained_support(base.Q,tuple(f.Q for f in folds))
    return RankedInfluence(base,tuple(folds),directions,span,len(unique))

def _groups(region,anchors=None):
    if anchors is None:return {p[2]for p in region.pins}
    return {p[2]for k in anchors for p in region.point(k).pins}

def _spec_signature(spec):
    return spec.key,spec.scope,spec.context,spec.time,spec.labels

def _point_signature(point):
    return point_manifest(point)

@dataclass(frozen=True)
class InfluenceCertificate:
    namespace:str
    cal_exact_sha:str
    map_digest:str
    support_digest:str
    cal_atlas:Atlas
    cal_anchors:tuple[str,...]
    gate:ReliabilityGate
    tolerance:float
    min_cal_groups:int
    max_failure:float
    min_direction_support:float
    direction_support:tuple[float,...]
    span_support:float
    fit_group_count:int
    _owner:object=field(repr=False,compare=False)
    execution_permitted:bool=field(default=False,init=False)

    def __reduce__(self):
        raise TypeError("in-process source-current certificate; re-certify after owner restore")

    @property
    def digest(self):
        return _sha(encode(dict(version="goa.ranked-influence.v2",namespace=self.namespace,cal_exact_sha=self.cal_exact_sha,map=self.map_digest,
            support=self.support_digest,cal=self.cal_atlas.digest,anchors=self.cal_anchors,
            gate=asdict(self.gate),tolerance=self.tolerance,min_cal_groups=self.min_cal_groups,
            max_failure=self.max_failure,min_direction_support=self.min_direction_support,
            direction_support=self.direction_support,span_support=self.span_support,fit_groups=self.fit_group_count,
            execution_permitted=False)))

@dataclass(frozen=True)
class InfluenceQualification:
    status:str
    certificate:InfluenceCertificate|None=None
    hkb_calls:int=0
    hkb_inspected:int=0
    direction_support:tuple[float,...]=()
    span_support:float|None=None
    execution_permitted:bool=field(default=False,init=False)

def _compute(m,cal,anchors,source_atlas,*,owner,tolerance,min_cal_groups,max_failure,min_direction_support):
    # Explicit same typed chart domains, not unrelated data projected into
    # a convenient basis. The calibration scope is exactly the named rows.
    a,b=(cal.region(r.spec.key)for r in (m.source_support,m.target_support))
    if any(_spec_signature(v.spec)!=_spec_signature(r.spec)for v,r in
           ((a,m.source_support),(b,m.target_support))):
        return "wrong_cal_chart",None,None
    if any(r.refusals or {p.anchor for p in r.points}!=set(anchors)for r in (a,b)):
        return "unverified_or_extra_cal_points",None,None
    if set(anchors)&set(m.fit_anchors+m.validation_anchors):
        return "dependent_influence_cal",None,None
    if source_atlas is not None:
        prior=source_atlas.region(m.source_support.spec.key)
        try:
            if any(_point_signature(a.point(k))!=_point_signature(prior.point(k))for k in anchors):
                return "different_cal_source_frame",None,None
        except KeyError:
            return "different_cal_source_frame",None,None
    support_groups=_groups(m.source_support)|_groups(m.target_support)
    cal_groups=_groups(a)|_groups(b)
    if support_groups&cal_groups:return "dependent_influence_cal",None,None
    cg=coalesce_groups(a,b,anchors)
    if len(set(cg))<min_cal_groups:return "insufficient_independent_cal",None,None
    if len(set(m.fit_group_components))<5:return "insufficient_independent_fit",None,None
    model=build_rank_influence(m)
    # Axis-wise diagonal scores are diagnostic only. Every linear
    # combination needs the worst principal support bound; two good
    # diagonals alone may hide an unstable off-diagonal direction.
    if not model.direction_support or model.span_support<min_direction_support:
        return "unstable_target_direction",None,model
    X,Y=(np.asarray([r.point(k).coordinate for k in anchors])for r in (a,b))
    score,_=model.scores(X)
    measured,_=m.map.target_parts(Y)
    error=np.linalg.norm(X@m.map.P-measured,axis=1)
    gate=calibrate_gate(score,error,cg,tolerance=tolerance,min_groups=min_cal_groups,max_failure=max_failure)
    if gate.threshold is None:return gate.status,None,model
    c=InfluenceCertificate(cal.namespace,exact_atlas_sha(cal),m.digest,m.support_digest,cal,anchors,gate,float(tolerance),
                           min_cal_groups,float(max_failure),float(min_direction_support),
                           model.direction_support,model.span_support,model.fit_group_count,owner)
    return "calibrated_candidate_only",c,model

def certify_influence_current(body,atlas,map_,cal_specs,cal_anchors,*,tolerance=.08,
                              min_cal_groups=3,max_failure=.10,min_direction_support=.80):
    require(type(map_)is RankedAtlasMap and type(cal_anchors)is tuple
            and 0<len(cal_anchors)==len(set(cal_anchors))<=128
            and type(cal_specs)is tuple and len(cal_specs)==2
            and all(type(s)is RegionSpec for s in cal_specs)
            and {s.key for s in cal_specs}=={map_.source_support.spec.key,map_.target_support.spec.key}
            and isinstance(tolerance,(int,float))and np.isfinite(tolerance)and tolerance>0
            and type(min_cal_groups)is int and min_cal_groups>=2
            and isinstance(max_failure,(int,float))and 0<=max_failure<=1
            and isinstance(min_direction_support,(int,float))and 0<=min_direction_support<=1,
            "bounded separate influence CAL policy")
    if not owner_matches(body,atlas):return InfluenceQualification("foreign_owner_namespace")
    # Existing strict source-current path verifies exact ranked certificate,
    # its complete support and each calibration source query.
    current=project_ranked_current(body,atlas,map_,cal_anchors)
    if current.status!="candidate_only":
        return InfluenceQualification(current.status,hkb_calls=current.hkb_calls,hkb_inspected=current.hkb_inspected)
    cal=extract(body,cal_specs)
    status,cert,model=_compute(map_,cal,cal_anchors,atlas,owner=body._owner,tolerance=tolerance,
            min_cal_groups=min_cal_groups,max_failure=max_failure,min_direction_support=min_direction_support)
    return InfluenceQualification(status,cert,current.hkb_calls+cal.hkb_calls,current.hkb_inspected+cal.hkb_inspected,
                                  ()if model is None else model.direction_support,None if model is None else model.span_support)

@dataclass(frozen=True)
class InfluencePoint:
    anchor:str
    status:str
    score:float|None=None
    direction_spread:tuple[float,...]=()
    direction_support:tuple[float,...]=()
    span_support:float|None=None
    unknown_target_rank:int=0
    certificate_digest:str|None=None
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class InfluenceProjectionBatch:
    status:str
    points:tuple[InfluencePoint,...]=()
    hkb_calls:int=0
    hkb_inspected:int=0
    execution_permitted:bool=field(default=False,init=False)

def project_influence_current(body,atlas,map_,certificate,anchors):
    require(type(map_)is RankedAtlasMap and type(certificate)is InfluenceCertificate
            and type(anchors)is tuple and 0<len(anchors)==len(set(anchors))<=128,"typed reliability request")
    if not owner_matches(body,atlas)or getattr(certificate,"namespace",None)!=atlas.namespace or getattr(certificate,"_owner",None)is not body._owner:
        return InfluenceProjectionBatch("foreign_owner_namespace")
    if (type(certificate.cal_atlas)is not Atlas or len(certificate.cal_atlas.regions)!=2
        or certificate.cal_atlas.namespace!=atlas.namespace
        or {r.spec.key for r in certificate.cal_atlas.regions}!={map_.source_support.spec.key,map_.target_support.spec.key}
        or type(certificate.gate)is not ReliabilityGate or certificate.gate.threshold is None
        or not np.isfinite(certificate.gate.threshold)or type(certificate.cal_anchors)is not tuple
        or not 0<len(certificate.cal_anchors)==len(set(certificate.cal_anchors))<=128
        or not np.isfinite(certificate.tolerance)or certificate.tolerance<=0
        or type(certificate.min_cal_groups)is not int or certificate.min_cal_groups<2
        or not 0<=certificate.max_failure<=1 or not 0<=certificate.min_direction_support<=1):
        return InfluenceProjectionBatch("invalid_influence_certificate")
    if certificate.map_digest!=map_.digest or certificate.support_digest!=map_.support_digest:
        return InfluenceProjectionBatch("wrong_influence_map")
    current=project_ranked_current(body,atlas,map_,anchors)
    if current.status not in ("candidate_only","partially_admitted"):
        return InfluenceProjectionBatch(current.status,hkb_calls=current.hkb_calls,hkb_inspected=current.hkb_inspected)
    # Exact separate CAL frames on every use, no persistent HKB result
    # cache and no trusting arbitrary certificate thresholds.
    cal=extract(body,tuple(r.spec for r in certificate.cal_atlas.regions))
    calls=current.hkb_calls+cal.hkb_calls;inspected=current.hkb_inspected+cal.hkb_inspected
    if (cal.digest!=certificate.cal_atlas.digest or not exact_atlas_equal(cal,certificate.cal_atlas)
        or exact_atlas_sha(cal)!=certificate.cal_exact_sha):
        return InfluenceProjectionBatch("stale_influence_cal",hkb_calls=calls,hkb_inspected=inspected)
    status,reconstructed,model=_compute(map_,cal,certificate.cal_anchors,None,owner=body._owner,
        tolerance=certificate.tolerance,min_cal_groups=certificate.min_cal_groups,max_failure=certificate.max_failure,
        min_direction_support=certificate.min_direction_support)
    if status!="calibrated_candidate_only"or reconstructed.digest!=certificate.digest:
        return InfluenceProjectionBatch("invalid_influence_certificate",hkb_calls=calls,hkb_inspected=inspected)
    support_groups=_groups(map_.source_support)|_groups(map_.target_support)
    cal_groups=set.union(*(_groups(r)for r in cal.regions))
    region=atlas.region(map_.source_support.spec.key);out=[]
    for p in current.points:
        if p.status not in ("partial_overlap_candidate","full_overlap_candidate"):
            out.append(InfluencePoint(p.anchor,p.status));continue
        point=region.point(p.anchor)
        if {v[2]for v in point.pins}&(support_groups|cal_groups) or p.anchor in map_.fit_anchors+map_.validation_anchors+certificate.cal_anchors:
            out.append(InfluencePoint(p.anchor,"dependent_reliability_query"));continue
        score,spread=model.scores(np.asarray([point.coordinate]))
        out.append(InfluencePoint(p.anchor,"calibrated_stable_candidate"if score[0]<=certificate.gate.threshold else
                                "unstable_point_candidate",float(score[0]),tuple(map(float,spread[0])),
                                model.direction_support,model.span_support,map_.map.unknown_target_rank,certificate.digest))
    # Reliability does not replace/create a projection, and callers cannot
    # turn a stability flag into fact authority.
    return InfluenceProjectionBatch("reliability_diagnostics_only",tuple(out),calls,inspected)
