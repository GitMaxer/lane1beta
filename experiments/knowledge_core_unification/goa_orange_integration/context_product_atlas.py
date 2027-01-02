"""G29 temporary product geometry over explicitly separate HKB charts.

No global stored metric. Caller supplies positive scale per chart, context
simplex shares, explicit candidate and query anchors. A zero-share chart is
not read or included in lineage. Positive-share missing or stale chart
refuses, rather than inventing missing coordinates. Scalar distance is
dimensionless weighted Euclidean product; factors preserve separate source,
roles and chart geometry. No graph search, fact write, native execution.
"""
from dataclasses import dataclass,field
import numpy as np
from ..goa_orange.cross_space import Atlas,RigidMap
from .atlas_query import rank_atlas_batch

@dataclass(frozen=True)
class ProductFactor:
    name:str
    atlas:Atlas
    transform:RigidMap
    scale:float
    def __post_init__(self):
        if type(self.name)is not str or not self.name or type(self.atlas)is not Atlas or type(self.transform)is not RigidMap or not np.isfinite(self.scale)or self.scale<=0:
            raise ValueError('explicit chart factor and positive unit scale')

@dataclass(frozen=True)
class FactorContribution:
    name:str
    map_digest:str
    share:float
    scale:float
    raw_squared_distance:float
    coordinate:tuple
    pins:tuple
    roles:tuple

@dataclass(frozen=True)
class ProductCandidate:
    identity:str
    anchor:str
    squared_distance:float
    factors:tuple
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class ProductResult:
    status:str
    candidates:tuple=()
    refusals:tuple=()
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class ProductBatch:
    results:tuple
    factor_calls:tuple
    hkb_calls:int
    hkb_inspected:int
    execution_permitted:bool=field(default=False,init=False)

def rank_context_product(body,factors,anchors,queries,shares,*,candidate_sets=None):
    if type(factors)is not tuple or not 1<=len(factors)<=16 or any(type(f)is not ProductFactor for f in factors)or len({f.name for f in factors})!=len(factors)or len({f.transform.digest for f in factors})!=len(factors):raise ValueError('bounded distinct product factors')
    if type(anchors)is not tuple or not 1<=len(anchors)<=4096 or len(set(anchors))!=len(anchors) or type(queries)is not tuple or not 1<=len(queries)<=64 or len(set(queries))!=len(queries):raise ValueError('bounded explicit anchors and query inventory')
    if candidate_sets is not None and (type(candidate_sets)is not tuple or len(candidate_sets)!=len(queries)or any(type(p)is not tuple or not p or len(set(p))!=len(p)for p in candidate_sets)or set().union(*(set(p)for p in candidate_sets))!=set(anchors)):
        raise ValueError('explicit candidate sets must exactly cover union')
    c=np.asarray(shares,dtype=float)
    if c.shape!=(len(queries),len(factors))or not np.isfinite(c).all()or np.any(c<0)or not np.allclose(c.sum(1),1.,rtol=0,atol=2e-12):raise ValueError('convex per-query context shares')
    tables={};counts=[];calls=inspected=0
    for i,f in enumerate(factors):
        active=np.flatnonzero(c[:,i]>0)
        if not len(active):
            counts.append((f.name,0,0));continue
        local=None if candidate_sets is None else tuple(candidate_sets[j]for j in active)
        union=anchors if local is None else tuple(dict.fromkeys(k for p in local for k in p))
        result=rank_atlas_batch(body,f.atlas,f.transform,union,tuple(queries[j]for j in active),candidate_sets=local)
        calls+=result.hkb_calls;inspected+=result.hkb_inspected;counts.append((f.name,result.hkb_calls,result.hkb_inspected))
        tables[i]={int(j):r for j,r in zip(active,result.results,strict=True)}
    out=[]
    for j,key in enumerate(queries):
        active=tuple(int(i)for i in np.flatnonzero(c[j]>0))
        data={i:{x.anchor:x for x in tables[i][j].candidates}for i in active}
        try:qid={factors[i].atlas.region(factors[i].transform.target).point(key).identity for i in active}
        except KeyError:
            out.append(ProductResult('unverified_query'));continue
        if len(qid)!=1:out.append(ProductResult('mismatched_query_identity'));continue
        rows=[];ref=[]
        for k in (anchors if candidate_sets is None else candidate_sets[j]):
            missing=tuple((factors[i].name,dict(tables[i][j].refusals).get(k,tables[i][j].status))for i in active if k not in data[i])
            if missing:
                ref.append((k,missing));continue
            if len({data[i][k].identity for i in active})!=1:
                ref.append((k,(('identity','mismatched_candidate'),)));continue
            values=tuple(FactorContribution(factors[i].name,factors[i].transform.digest,float(c[j,i]),float(factors[i].scale),data[i][k].squared_distance,data[i][k].coordinate,data[i][k].pins,data[i][k].roles)for i in active)
            dist=float(sum(v.share*v.raw_squared_distance/(v.scale*v.scale)for v in values))
            if not np.isfinite(dist)or dist<0:raise ValueError('nonfinite context product')
            rows.append(ProductCandidate(data[active[0]][k].identity,k,dist,values))
        out.append(ProductResult('candidate_only'if rows and not ref else 'partially_admitted'if rows else 'no_admitted_candidates',tuple(sorted(rows,key=lambda x:(x.squared_distance,x.anchor))),tuple(ref)))
    return ProductBatch(tuple(out),tuple(counts),calls,inspected)
