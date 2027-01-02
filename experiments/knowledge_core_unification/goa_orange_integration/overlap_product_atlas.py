"""G33 context product over deliberately partial local subspaces.

Each factor is a qualified ranked overlap; compare candidate and observed
query *only in that overlap*. Unknown complements remain marked; score is
not full target distance, conditional rank only. No graph, fact write,
authority or shared source voting. Zero-share factors not read.
"""
from dataclasses import dataclass,field,replace
import numpy as np
from ..goa_orange.cross_space import Atlas,extract
from ..goa_orange.cross_space_ranked import RankedAtlasMap,project_ranked_current

@dataclass(frozen=True)
class OverlapFactor:
    name:str
    atlas:Atlas
    map:RankedAtlasMap
    scale:float
    def __post_init__(self):
        if type(self.name)is not str or not self.name or type(self.atlas)is not Atlas or type(self.map)is not RankedAtlasMap or not np.isfinite(self.scale)or self.scale<=0:raise ValueError('explicit partial chart and scale')

@dataclass(frozen=True)
class OverlapContribution:
    name:str
    map_digest:str
    share:float
    scale:float
    projected_overlap:tuple
    observed_query_overlap:tuple
    unknown_rank:int
    overlap_distance:float
    pins:tuple
    roles:tuple

@dataclass(frozen=True)
class OverlapProductCandidate:
    identity:str
    anchor:str
    overlap_score:float
    factors:tuple
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class OverlapProductResult:
    status:str
    candidates:tuple=()
    refusals:tuple=()
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class OverlapProductBatch:
    results:tuple
    factor_calls:tuple
    hkb_calls:int
    hkb_inspected:int
    execution_permitted:bool=field(default=False,init=False)

def rank_overlap_product(body,factors,anchors,queries,shares,*,candidate_sets=None):
    if type(factors)is not tuple or not 1<=len(factors)<=8 or any(type(f)is not OverlapFactor for f in factors)or len({f.name for f in factors})!=len(factors)or len({f.map.digest for f in factors})!=len(factors):raise ValueError('distinct explicit factors')
    if type(anchors)is not tuple or not 1<=len(anchors)<=128 or len(set(anchors))!=len(anchors)or type(queries)is not tuple or not 1<=len(queries)<=64 or len(set(queries))!=len(queries):raise ValueError('bounded anchors and queries')
    scopes=tuple(anchors for _ in queries)if candidate_sets is None else candidate_sets
    if type(scopes)is not tuple or len(scopes)!=len(queries)or any(type(p)is not tuple or not p or len(set(p))!=len(p)for p in scopes)or set().union(*(set(p)for p in scopes))!=set(anchors):raise ValueError('explicit candidate scope union')
    c=np.asarray(shares,dtype=float)
    if c.shape!=(len(queries),len(factors))or not np.isfinite(c).all()or np.any(c<0)or not np.allclose(c.sum(1),1.,rtol=0,atol=2e-12):raise ValueError('per-query context simplex')
    tables={};counts=[];calls=inspected=0
    for i,f in enumerate(factors):
        active=tuple(int(j)for j in np.flatnonzero(c[:,i]>0))
        if not active:counts.append((f.name,0,0));continue
        target=f.atlas.region(f.map.target_support.spec.key);known={}
        for j in active:
            try:known[j]=target.point(queries[j])
            except KeyError:continue
        if not known:
            tables[i]=({},{});counts.append((f.name,0,0));continue
        packets=tuple(dict.fromkeys(r.packet for q in known.values()for r in q.evidence))
        fresh=extract(body,(replace(target.spec,packets=packets),));valid={}
        for j,q in known.items():
            try:now=fresh.regions[0].point(q.anchor)
            except KeyError:continue
            if now==q:valid[j]=q
        sub=tuple(dict.fromkeys(k for j in valid for k in scopes[j]))
        p=project_ranked_current(body,f.atlas,f.map,sub)if sub else None
        nc=fresh.hkb_calls+(p.hkb_calls if p else 0);ni=fresh.hkb_inspected+(p.hkb_inspected if p else 0);calls+=nc;inspected+=ni;counts.append((f.name,nc,ni))
        pts={v.anchor:v for v in p.points if v.status in ('partial_overlap_candidate','full_overlap_candidate')}if p else {}
        tables[i]=(valid,pts)
    out=[]
    for j,key in enumerate(queries):
        active=tuple(int(i)for i in np.flatnonzero(c[j]>0));rows=[];ref=[]
        if any(j not in tables[i][0]for i in active):
            out.append(OverlapProductResult('unqualified_query'));continue
        if len({tables[i][0][j].identity for i in active})!=1:out.append(OverlapProductResult('mismatched_query_identity'));continue
        for k in scopes[j]:
            missing=tuple(factors[i].name for i in active if k not in tables[i][1])
            if missing:ref.append((k,missing));continue
            if len({tables[i][1][k].identity for i in active})!=1:ref.append((k,('mismatched_identity',)));continue
            vs=[]
            for i in active:
                q,p=tables[i][0][j],tables[i][1][k];f=factors[i]
                z=np.asarray(p.target_basis)@(np.asarray(q.coordinate)-np.asarray(p.target_origin));d=float(np.sum((np.asarray(p.overlap_coordinates)-z)**2))
                vs.append(OverlapContribution(f.name,p.map_digest,float(c[j,i]),float(f.scale),p.overlap_coordinates,tuple(map(float,z)),p.unknown_target_rank,d,tuple(sorted(set(p.pins)|set(q.pins))),tuple(sorted(set(p.typed_roles)|set(q.roles)))))
            score=float(sum(v.share*v.overlap_distance/(v.scale*v.scale)for v in vs))
            if not np.isfinite(score)or score<0:raise ValueError('invalid overlap product score')
            rows.append(OverlapProductCandidate(tables[active[0]][1][k].identity,k,score,tuple(vs)))
        out.append(OverlapProductResult('conditional_overlap_product'if rows and not ref else 'partially_admitted'if rows else 'no_admitted_candidates',tuple(sorted(rows,key=lambda x:(x.overlap_score,x.anchor))),tuple(ref)))
    return OverlapProductBatch(tuple(out),tuple(counts),calls,inspected)
