"""G45 source-current *relation-only* local chart under group translation nuisance.

Conditional relative fit must beat strong same-rank absolute and zero
displacement controls on independent CAL groups. Both points must be
explicit current source observations sharing a declared witness group
(a dependency/origin assumption, not proof of causal common translation).
No absolute target point, no hidden target read or authority.
"""
from dataclasses import dataclass,field,replace
import numpy as np
from ..hkb.contract import encode
from ..hkb.body import KnowledgeBody
from ..goa_orange.cross_space import Atlas,Region,extract,_sha,_region_evidence_consistent
from ..goa_orange.cross_space_ranked import _support_region,_read_subset,coalesce_groups,_group_set
from .relative_chart_map import RelativeChart,fit_relative_family

@dataclass(frozen=True)
class RelativeAtlasMap:
    chart:RelativeChart
    absolute_control:RelativeChart
    source_support:Region
    target_support:Region
    fit:tuple
    cal:tuple
    fit_groups:tuple
    cal_groups:tuple
    rank:int
    tolerance:float
    min_coverage:float
    min_gain:float
    metrics:tuple
    fit_scores:tuple
    execution_permitted:bool=field(default=False,init=False)
    @property
    def digest(self):
        return _sha(encode(dict(schema='goa.relative-atlas.v1',chart=self.chart.map.digest,absolute=self.absolute_control.map.digest,source=self.source_support.digest,target=self.target_support.digest,fit=self.fit,cal=self.cal,fit_groups=self.fit_groups,cal_groups=self.cal_groups,rank=self.rank,tolerance=self.tolerance,min_coverage=self.min_coverage,min_gain=self.min_gain,metrics=self.metrics,fit_scores=self.fit_scores)))

@dataclass(frozen=True)
class RelativeAlignment:
    status:str
    candidate:RelativeAtlasMap|None=None
    metrics:tuple=()
    execution_permitted:bool=field(default=False,init=False)

def _components(a,b,anchors):
    g=coalesce_groups(a,b,anchors)
    return g,tuple({k:g.count(k)for k in g}.values())

def _pairs(x,y,groups):
    from itertools import combinations
    dx=[];dy=[];g=[]
    for k in sorted(set(groups)):
        indices=[j for j,v in enumerate(groups)if v==k]
        for i,j in combinations(indices,2):
            dx.append(x[j]-x[i]);dy.append(y[j]-y[i]);g.append(k)
    return np.asarray(dx),np.asarray(dy),np.asarray(g)

def _balanced(x,g):
    return float(np.mean([np.mean(x[g==v])for v in sorted(set(g.tolist()))]))

def _score(m,dx,dy,g):
    z=m.displacement(np.zeros_like(dx),dx);q=m.map.Q;actual=dy@q.T;res=dy-actual@q
    delta=np.sum((z-actual)**2,axis=1);unknown=np.sum(res*res,axis=1);energy=np.sum(dy*dy,axis=1)
    return (_balanced(delta+unknown,g),float(np.max(np.sqrt(delta))),_balanced(np.sum(actual*actual,axis=1),g)/max(_balanced(energy,g),1e-30))

def align_relative_atlas(atlas,source,target,*,fit,cal,rank,tolerance,min_coverage=.30,min_gain=.02):
    if type(atlas)is not Atlas or source==target or type(fit)is not tuple or type(cal)is not tuple or not 6<=len(fit)<=128 or not 4<=len(cal)<=128 or len(set(fit))!=len(fit)or len(set(cal))!=len(cal)or set(fit)&set(cal):
        raise ValueError('explicit bounded independent relative anchors')
    a,b=atlas.region(source),atlas.region(target)
    if a.spec.scope!=b.spec.scope or type(rank)is not int or not 1<=rank<=min(a.width,b.width)or not np.isfinite(tolerance)or tolerance<=0 or not 0<min_coverage<=1 or not 0<=min_gain<1:raise ValueError('explicit relative rank policy')
    if not set(fit+cal)<=({p.anchor for p in a.points}&{p.anchor for p in b.points}):return RelativeAlignment('unverified_overlap')
    if not _region_evidence_consistent(a,fit+cal)or not _region_evidence_consistent(b,fit+cal):return RelativeAlignment('inconsistent_region_evidence')
    groups=lambda anchors:set().union(*(_group_set(a,b,k)for k in anchors))
    if groups(fit)&groups(cal):return RelativeAlignment('nonindependent_validation_groups')
    fg,fc=_components(a,b,fit);cg,cc=_components(a,b,cal)
    if len(fc)<3 or len(cc)<2 or min(fc+cc)<2:return RelativeAlignment('insufficient_independent_relative_groups')
    sa,sb=_support_region(a,fit+cal),_support_region(b,fit+cal)
    x,y=(np.asarray([r.point(k).coordinate for k in fit])for r in (sa,sb));vx,vy=(np.asarray([r.point(k).coordinate for k in cal])for r in (sa,sb))
    (rel,),rs=fit_relative_family(x,y,fg,ranks=(rank,),mode='relative');(abs_,),ats=fit_relative_family(x,y,fg,ranks=(rank,),mode='absolute_control')
    if rel.map.effective_rank==0:return RelativeAlignment('rank_zero_relative')
    dx,dy,g=_pairs(vx,vy,cg);rscore=_score(rel,dx,dy,g);ascore=_score(abs_,dx,dy,g);zero=_balanced(np.sum(dy*dy,axis=1),g)
    baseline=min(ascore[0],zero);gain=1-rscore[0]/baseline if baseline>1e-20 else -1.
    metrics=(('relative_full_diagnostic_mse',rscore[0]),('absolute_full_diagnostic_mse',ascore[0]),('zero_mse',zero),('max_overlap_error',rscore[1]),('retained_energy',rscore[2]),('relative_gain',gain))
    if rscore[1]>tolerance:return RelativeAlignment('inconsistent_relative_validation',metrics=metrics)
    if rscore[2]<min_coverage:return RelativeAlignment('insufficient_relative_coverage',metrics=metrics)
    if gain<min_gain:return RelativeAlignment('no_relative_gain',metrics=metrics)
    m=RelativeAtlasMap(rel,abs_,sa,sb,fit,cal,fg,cg,rank,float(tolerance),float(min_coverage),float(min_gain),metrics,(rs,ats))
    return RelativeAlignment('relative_overlap_candidate',m,metrics)

@dataclass(frozen=True)
class RelativePair:
    status:str
    left:str
    right:str
    identities:tuple=()
    overlap:tuple=()
    basis:tuple=()
    unknown_rank:int|None=None
    origin_groups:tuple=()
    pins:tuple=()
    roles:tuple=()
    map_digest:str|None=None
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class RelativePairBatch:
    status:str
    pairs:tuple=()
    hkb_calls:int=0
    hkb_inspected:int=0
    execution_permitted:bool=field(default=False,init=False)

def project_relative_current(body,atlas,map_,pairs):
    if type(body)is not KnowledgeBody or type(atlas)is not Atlas or type(map_)is not RelativeAtlasMap or type(pairs)is not tuple or not 1<=len(pairs)<=128 or len(set(pairs))!=len(pairs)or any(type(p)is not tuple or len(p)!=2 or p[0]==p[1]for p in pairs):raise ValueError('bounded explicit relative pairs')
    if body._owner.namespace!=atlas.namespace:return RelativePairBatch('foreign_atlas_namespace')
    try:a=atlas.region(map_.source_support.spec.key);b=atlas.region(map_.target_support.spec.key);sa=_support_region(a,map_.fit+map_.cal);sb=_support_region(b,map_.fit+map_.cal)
    except KeyError:return RelativePairBatch('wrong_support_generation')
    if (sa.digest,sb.digest)!=(map_.source_support.digest,map_.target_support.digest):return RelativePairBatch('wrong_support_generation')
    old={};packets=set(sa.spec.packets)
    for k in {v for p in pairs for v in p}:
        try:point=a.point(k)
        except KeyError:continue
        old[k]=point;packets.update(r.packet for r in point.evidence)
    current=extract(body,(replace(sa.spec,packets=tuple(sorted(packets))),sb.spec));ca=current.region(a.spec.key);cb=current.region(b.spec.key)
    rsa=_read_subset(ca,sa.spec.packets);rsb=_read_subset(cb,sb.spec.packets)
    if (rsa.digest,rsb.digest)!=(sa.digest,sb.digest):return RelativePairBatch('stale_support_hkb',hkb_calls=current.hkb_calls,hkb_inspected=current.hkb_inspected)
    support=Atlas(current.namespace,tuple(sorted((rsa,rsb),key=lambda r:r.spec.key)),current.hkb_calls,current.hkb_inspected)
    check=align_relative_atlas(support,a.spec.key,b.spec.key,fit=map_.fit,cal=map_.cal,rank=map_.rank,tolerance=map_.tolerance,min_coverage=map_.min_coverage,min_gain=map_.min_gain)
    if check.candidate is None or check.candidate.digest!=map_.digest:return RelativePairBatch('unqualified_relative_map',hkb_calls=current.hkb_calls,hkb_inspected=current.hkb_inspected)
    live={}
    for k,p in old.items():
        local=_read_subset(ca,tuple(r.packet for r in p.evidence))
        try:q=local.point(k)
        except KeyError:continue
        if q==p:live[k]=q
    pp=set(rsa.pins)|set(rsb.pins);rr={role for r in (rsa,rsb)for p in r.points for role in p.roles};m=map_.chart.map;basis=tuple(tuple(map(float,row))for row in m.Q);out=[]
    for left,right in pairs:
        if left not in live or right not in live:out.append(RelativePair('unqualified_source_endpoint',left,right));continue
        x,y=live[left],live[right];groups={p[2]for p in x.pins}&{p[2]for p in y.pins}
        if not groups:out.append(RelativePair('unqualified_common_origin',left,right));continue
        z=map_.chart.displacement(x.coordinate,y.coordinate)
        out.append(RelativePair('conditional_relative_overlap',left,right,(x.identity,y.identity),tuple(map(float,z)),basis,m.unknown_target_rank,tuple(sorted(groups)),tuple(sorted(pp|set(x.pins)|set(y.pins))),tuple(sorted(rr|set(x.roles)|set(y.roles))),map_.digest))
    return RelativePairBatch('conditional_only'if all(v.status=='conditional_relative_overlap'for v in out)else 'partially_admitted',tuple(out),current.hkb_calls,current.hkb_inspected)
