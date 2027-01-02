"""Source-current stable partial geometry, derived from a qualified chart.

No replacing original map authority. Stable subspace selected solely from
whole FIT-group fold rowspaces; independent additional CAL verifies
projected error, measured-energy coverage, gain over FIT mean. Exact
current base map/read and separate CAL frames rechecked every use.
Never return discarded combinations or unknown orthogonal complement.
"""
from __future__ import annotations

from dataclasses import dataclass,field
import numpy as np
from ..hkb.contract import encode,require
from .cross_space import Atlas,RegionSpec,extract,_sha
from .cross_space_ranked import RankedAtlasMap,coalesce_groups,project_ranked_current
from .cross_space_influence import build_rank_influence,_groups,_spec_signature,_point_signature
from .stable_subspace import StableSubspace,select_stable_subspace,_GUARD
from .exact_scope import owner_matches,exact_atlas_equal,exact_atlas_sha

@dataclass(frozen=True)
class StableChartCertificate:
    namespace:str
    cal_exact_sha:str
    map_digest:str
    support_digest:str
    subspace:StableSubspace
    cal_atlas:Atlas
    cal_anchors:tuple[str,...]
    tolerance:float
    min_cal_groups:int
    min_cal_coverage:float
    min_gain:float
    cal_overlap_max:float
    cal_coverage:float
    cal_gain:float
    _owner:object=field(repr=False,compare=False)
    execution_permitted:bool=field(default=False,init=False)

    def __reduce__(self):
        raise TypeError("in-process source-current certificate; re-certify after owner restore")

    @property
    def digest(self):
        return _sha(encode(dict(version="goa.stable-local-chart.v2",namespace=self.namespace,cal_exact_sha=self.cal_exact_sha,map=self.map_digest,
                support=self.support_digest,subspace=self.subspace.digest,cal=self.cal_atlas.digest,
                anchors=self.cal_anchors,tolerance=self.tolerance,min_cal_groups=self.min_cal_groups,
                min_cal_coverage=self.min_cal_coverage,min_gain=self.min_gain,cal_overlap_max=self.cal_overlap_max,
                cal_coverage=self.cal_coverage,cal_gain=self.cal_gain,execution_permitted=False)))

@dataclass(frozen=True)
class StableQualification:
    status:str
    certificate:StableChartCertificate|None=None
    rank:int=0
    rank_upper_bound:int=0
    worst_support:float=0.
    hkb_calls:int=0
    hkb_inspected:int=0
    execution_permitted:bool=field(default=False,init=False)

def _qualify(m,cal,anchors,source_atlas,*,owner,threshold,tolerance,min_cal_groups,min_cal_coverage,min_gain):
    a,b=(cal.region(r.spec.key)for r in (m.source_support,m.target_support))
    if any(_spec_signature(v.spec)!=_spec_signature(r.spec)for v,r in ((a,m.source_support),(b,m.target_support))):
        return "wrong_cal_chart",None,None
    if any(r.refusals or {p.anchor for p in r.points}!=set(anchors)for r in (a,b)):
        return "unverified_or_extra_cal_points",None,None
    if set(anchors)&set(m.fit_anchors+m.validation_anchors)or (
            (_groups(m.source_support)|_groups(m.target_support))&(_groups(a)|_groups(b))):
        return "dependent_stable_cal",None,None
    if source_atlas is not None:
        prior=source_atlas.region(m.source_support.spec.key)
        try:
            if any(_point_signature(a.point(k))!=_point_signature(prior.point(k))for k in anchors):
                return "different_cal_source_frame",None,None
        except KeyError:return "different_cal_source_frame",None,None
    cg=coalesce_groups(a,b,anchors)
    if len(set(cg))<min_cal_groups:return "insufficient_independent_cal",None,None
    if len(set(m.fit_group_components))<5:return "insufficient_independent_fit",None,None
    if not 1<=m.map.effective_rank<=16:return "unsupported_stable_rank_width",None,None
    influence=build_rank_influence(m)
    sub=select_stable_subspace(m.map.Q,tuple(f.Q for f in influence.folds),threshold=threshold)
    if sub.rank==0:return "no_certified_stable_subspace",None,sub
    # True observed target only in independent CAL. Stable coordinates
    # derive from base known overlap; extra complement is not constructed.
    X,Y=(np.asarray([r.point(k).coordinate for k in anchors])for r in (a,b))
    pred=(X@m.map.P)@sub.coefficients;residual=Y-m.map.origin
    measured=residual@sub.target_basis.T
    error=np.linalg.norm(pred-measured,axis=1)
    _,inv,counts=np.unique(cg,return_inverse=True,return_counts=True);w=1./counts[inv];w/=w.sum()
    known=float(w@np.sum(measured**2,axis=1));total=float(w@np.sum(residual**2,axis=1))
    coverage=known/total if total>1e-14 else 0.
    fy=np.asarray([m.target_support.point(k).coordinate for k in m.fit_anchors])
    _,fi,fc=np.unique(m.fit_group_components,return_inverse=True,return_counts=True);fw=1./fc[fi];fw/=fw.sum()
    baseline=(fw@fy-m.map.origin)@sub.target_basis.T
    baseline_error=float(w@np.sum((measured-baseline)**2,axis=1))
    gain=1.-float(w@(error**2))/baseline_error if baseline_error>1e-14 else -1.
    emax=float(np.max(error))
    if coverage<min_cal_coverage:return "insufficient_stable_coverage",None,sub
    if emax>tolerance:return "inconsistent_stable_validation",None,sub
    if gain<min_gain:return "no_stable_gain_over_mean",None,sub
    cert=StableChartCertificate(cal.namespace,exact_atlas_sha(cal),m.digest,m.support_digest,sub,cal,anchors,float(tolerance),
            min_cal_groups,float(min_cal_coverage),float(min_gain),emax,coverage,gain,owner)
    return "stable_partial_candidate_only",cert,sub

def certify_stable_current(body,atlas,map_,cal_specs,cal_anchors,*,threshold=.80,tolerance=.08,
                           min_cal_groups=3,min_cal_coverage=.20,min_gain=.05):
    require(type(map_)is RankedAtlasMap and type(cal_anchors)is tuple
            and 0<len(cal_anchors)==len(set(cal_anchors))<=128
            and type(cal_specs)is tuple and len(cal_specs)==2 and all(type(s)is RegionSpec for s in cal_specs)
            and {s.key for s in cal_specs}=={map_.source_support.spec.key,map_.target_support.spec.key}
            and isinstance(threshold,(int,float))and 0<threshold<1
            and isinstance(tolerance,(int,float))and np.isfinite(tolerance)and tolerance>0
            and type(min_cal_groups)is int and min_cal_groups>=2
            and isinstance(min_cal_coverage,(int,float))and 0<min_cal_coverage<=1
            and isinstance(min_gain,(int,float))and 0<=min_gain<1,"bounded separate stable CAL policy")
    if not owner_matches(body,atlas):return StableQualification("foreign_owner_namespace")
    current=project_ranked_current(body,atlas,map_,cal_anchors)
    if current.status!="candidate_only":
        return StableQualification(current.status,hkb_calls=current.hkb_calls,hkb_inspected=current.hkb_inspected)
    cal=extract(body,cal_specs)
    status,cert,sub=_qualify(map_,cal,cal_anchors,atlas,owner=body._owner,threshold=threshold,tolerance=tolerance,
            min_cal_groups=min_cal_groups,min_cal_coverage=min_cal_coverage,min_gain=min_gain)
    return StableQualification(status,cert,0 if sub is None else sub.rank,0 if sub is None else sub.rank_upper_bound,
            0. if sub is None else sub.worst_principal_support,current.hkb_calls+cal.hkb_calls,
            current.hkb_inspected+cal.hkb_inspected)

@dataclass(frozen=True)
class StableProjection:
    status:str
    anchor:str
    identity:str|None=None
    stable_coordinates:tuple[float,...]=()
    target_basis:tuple[tuple[float,...],...]=()
    target_origin:tuple[float,...]=()
    unknown_target_rank:int=0
    pins:tuple=()
    typed_roles:tuple=()
    map_digest:str|None=None
    certificate_digest:str|None=None
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class StableProjectionBatch:
    status:str
    points:tuple[StableProjection,...]=()
    hkb_calls:int=0
    hkb_inspected:int=0
    execution_permitted:bool=field(default=False,init=False)

def project_stable_current(body,atlas,map_,certificate,anchors):
    require(type(map_)is RankedAtlasMap and type(certificate)is StableChartCertificate
            and type(anchors)is tuple and 0<len(anchors)==len(set(anchors))<=128,"typed stable request")
    if not owner_matches(body,atlas)or getattr(certificate,"namespace",None)!=atlas.namespace or getattr(certificate,"_owner",None)is not body._owner:
        return StableProjectionBatch("foreign_owner_namespace")
    if (type(certificate.cal_atlas)is not Atlas or len(certificate.cal_atlas.regions)!=2
        or certificate.cal_atlas.namespace!=atlas.namespace
        or {r.spec.key for r in certificate.cal_atlas.regions}!={map_.source_support.spec.key,map_.target_support.spec.key}
        or type(certificate.subspace)is not StableSubspace or not 1<=certificate.subspace.rank<=map_.map.effective_rank
        or not 0<certificate.subspace.threshold<1
        or certificate.subspace.worst_principal_support<certificate.subspace.threshold+_GUARD
        or type(certificate.cal_anchors)is not tuple or not 0<len(certificate.cal_anchors)==len(set(certificate.cal_anchors))<=128
        or not np.isfinite(certificate.tolerance)or certificate.tolerance<=0
        or type(certificate.min_cal_groups)is not int or certificate.min_cal_groups<2
        or not 0<certificate.min_cal_coverage<=1 or not 0<=certificate.min_gain<1):
        return StableProjectionBatch("invalid_stable_certificate")
    if certificate.map_digest!=map_.digest or certificate.support_digest!=map_.support_digest:
        return StableProjectionBatch("wrong_stable_map")
    current=project_ranked_current(body,atlas,map_,anchors)
    if current.status not in ("candidate_only","partially_admitted"):
        return StableProjectionBatch(current.status,hkb_calls=current.hkb_calls,hkb_inspected=current.hkb_inspected)
    cal=extract(body,tuple(r.spec for r in certificate.cal_atlas.regions))
    calls=current.hkb_calls+cal.hkb_calls;inspected=current.hkb_inspected+cal.hkb_inspected
    if (cal.digest!=certificate.cal_atlas.digest or not exact_atlas_equal(cal,certificate.cal_atlas)
        or exact_atlas_sha(cal)!=certificate.cal_exact_sha):
        return StableProjectionBatch("stale_stable_cal",hkb_calls=calls,hkb_inspected=inspected)
    status,reconstructed,sub=_qualify(map_,cal,certificate.cal_anchors,None,owner=body._owner,
        threshold=certificate.subspace.threshold,tolerance=certificate.tolerance,
        min_cal_groups=certificate.min_cal_groups,min_cal_coverage=certificate.min_cal_coverage,min_gain=certificate.min_gain)
    if status!="stable_partial_candidate_only"or reconstructed.digest!=certificate.digest:
        return StableProjectionBatch("invalid_stable_certificate",hkb_calls=calls,hkb_inspected=inspected)
    # Use exact original current overlap coordinates and only stable
    # coefficient projection. Additional independent CAL evidence pins
    # are explicit dependencies; no hidden fill of discarded directions.
    cpins={p for r in cal.regions for p in r.pins};croles={v for r in cal.regions for p in r.points for v in p.roles}
    support_groups=_groups(map_.source_support)|_groups(map_.target_support)
    cal_groups={p[2]for p in cpins};region=atlas.region(map_.source_support.spec.key)
    basis=tuple(tuple(map(float,row))for row in sub.target_basis);out=[]
    for p in current.points:
        if p.status not in ("partial_overlap_candidate","full_overlap_candidate"):
            out.append(StableProjection(p.status,p.anchor));continue
        point=region.point(p.anchor)
        if {v[2]for v in point.pins}&(support_groups|cal_groups)or p.anchor in map_.fit_anchors+map_.validation_anchors+certificate.cal_anchors:
            out.append(StableProjection("dependent_stable_query",p.anchor));continue
        z=np.asarray(p.overlap_coordinates)@sub.coefficients
        out.append(StableProjection("stable_partial_candidate_only",p.anchor,p.identity,tuple(map(float,z)),
            basis,p.target_origin,sub.unknown_target_rank,tuple(sorted(set(p.pins)|cpins)),
            tuple(sorted(set(p.typed_roles)|croles)),map_.digest,certificate.digest))
    return StableProjectionBatch("stable_diagnostics_only",tuple(out),calls,inspected)
