"""Wave15A identity-free candidate search in compressed M coefficients.

Exact metric factorization, not an approximate nearest-neighbour algorithm.
No hidden identity in the query and no unbound prototype cache. A chart
distances via quadratic form on local learned coordinates; out-of-manifold
full records use the same metric. No geometric candidate authorizes a fact.
"""
import numpy as np
import heapq
from hashlib import sha256
from ..hkb.contract import encode,name,integer,require
from ..hkb.lattice import Field
from ..hkb.content_search import Search,Hit,distance
from .memory import free
from .manifold import ManifoldMemory,ManifoldSlot
from .orthogonal import OrthoMemory
from .lazy_restriction import LazyRestrictionMemory
from .index_plan import IndexPlan,indices as planned_indices

def _metric(cue,mask,level_weight):
    """Align the observed cue to a stored mask, not a missing value zero.
    The weights for missing facets are exactly zero in the quadratic form;
    absence contributes separately to coverage penalty.
    """
    lookup={i:(level,p) for i,level,p in cue.rows}
    axes=[i for i in range(64) if mask>>i&1]
    count=sum(i in lookup for i in axes)
    if not count:return None
    target=np.zeros(3*len(axes));weights=np.zeros_like(target)
    for j,i in enumerate(axes):
        if i not in lookup:continue
        level,p=lookup[i];target[3*j:3*j+3]=free(Field(((i,level,p),)))
        # Equilateral vertices: ||Δp @ V||^2/3 = ||Δp||^2/2;
        # T is orthonormal on simplex tangent. Ordinal coordinate already /63.
        weights[3*j:3*j+3]=[(1.-level_weight)*.5]*2+[level_weight]
    return target,weights/count,count/len(cue.rows),count

def _chart_metric(chart,metric):
    q,w,coverage,n=metric;mean,a=chart.arrays();delta=mean-q
    g=a.T@(w[:,None]*a);b=a.T@(w*delta);c=float((w*delta)@delta)
    return g,b,c,coverage,n

def _score(x,sl,charts,metric,cache):
    q,w,coverage,n=metric
    if sl.chart is None or sl.residual:
        actual=x if sl.chart is None else charts[sl.chart].expand_sparse(x,sl.residual)
        d=actual-q;value=float((w*d)@d)
    else:
        if sl.chart not in cache:cache[sl.chart]=_chart_metric(charts[sl.chart],metric)
        g,b,c,coverage,n=cache[sl.chart]
        value=float(x@g@x+2*b@x+c)
    # Tiny negative from cancellation only, not a negative squared distance.
    if value < -1e-10 or not np.isfinite(value):raise ValueError("invalid distance")
    return max(0.,value)+1.-coverage,coverage,n

def _score_many(coeff,slots,charts,cache):
    # Group records by exact chart/mask. Each group has the same metric and
    # coefficient dimension; matrix-free vectorization does not cache values.
    out=[];groups={}
    for sl,offset,m in slots:
        groups.setdefault((sl.chart,sl.slot.mask,sl.residual),[]).append((sl,offset,m))
    for (chart,mask,residual),entries in groups.items():
        metric=entries[0][2];q,w,coverage,n=metric
        X=np.stack([coeff[offset:offset+sl.count] for sl,offset,_ in entries])
        if chart is None or residual:
            if chart is not None:
                model=charts[chart];mean,a=model.arrays()
                actual=mean+X[:,:model.rank]@a.T
                axes=[i for i in range(64) if mask>>i&1]
                for k,j in enumerate(j for j,i in enumerate(axes) if residual>>i&1):
                    actual[:,3*j:3*j+3]+=X[:,model.rank+3*k:model.rank+3*k+3]
            else:actual=X
            d=actual-q;score=np.square(d)@w
        else:
            if chart not in cache:cache[chart]=_chart_metric(charts[chart],metric)
            g,b,c,coverage,n=cache[chart]
            score=np.einsum("ni,ij,nj->n",X,g,X)+2*(X@b)+c
        if not np.isfinite(score).all() or min(score)<-1e-10:raise ValueError("invalid distance")
        for (sl,_,_),v in zip(entries,np.maximum(score,0.)+1.-coverage,strict=True):
            out.append(Hit(sl.key,float(v),coverage,n,sl.slot.proof))
    return out

def search(memory,location,predicate,from_role,to_role,cue,*,top_k=4,max_pages=64,
           min_coverage=.5,min_margin=.01,max_score=.4,level_weight=.5,
           prune=True,reference=False,index_plan=None,vectorized=True):
    require(type(memory) in (ManifoldMemory,LazyRestrictionMemory,OrthoMemory) and type(cue)is Field,"typed manifold memory/cue")
    scope,context,time=location;location=(name(scope),name(context),integer(time))
    predicate,from_role,to_role=map(name,(predicate,from_role,to_role))
    require(type(top_k)is int and 1<=top_k<=16 and type(max_pages)is int and 1<=max_pages<=256
            and type(prune)is bool and type(reference)is bool and type(vectorized)is bool,"bounded search")
    require(all(type(v) in (float,int) and np.isfinite(v) and 0<=v<=1
                for v in (min_coverage,min_margin,max_score,level_weight)),"bounded metric")
    cue=Field(tuple((i,level,tuple(p)) for i,level,p in cue.rows))
    pin=sha256(encode([location,predicate,from_role,to_role,cue.rows])).hexdigest()
    def finish(status,**kw):return Search(status,memory.generation,pin,**kw)
    if not memory.current():return finish("stale")
    if not memory.content_current() or memory._validated_generation!=memory.generation:return finish("interference")
    if not cue.rows:return finish("unknown_cue")
    if index_plan is not None:
        require(type(index_plan)is IndexPlan and not reference and type(memory)is not OrthoMemory,"explicit coefficient index plan")
        plan_entries=index_plan.verified_entries(memory)
        if plan_entries is None:return finish("stale_index_plan")
    else:plan_entries=None
    roles=memory.owner.roles.get(predicate)
    if roles is None or (from_role,to_role) not in (roles,roles[::-1]) or predicate not in memory.predicates:
        return finish("unknown_schema")
    prefix=(*location,predicate,from_role)
    pages=[];eligible=0;metric_cache={};chart_metrics={}
    try:charts=memory.effective_charts() if type(memory)is LazyRestrictionMemory else {} if type(memory)is OrthoMemory else {c.digest:c for c in memory.charts}
    except ValueError:return finish("interference")
    for i,page in enumerate(memory.pages):
        slots=[];offset=0
        for entry in page.slots:
            sl=ManifoldSlot(entry,3*entry.mask.bit_count(),None) if type(memory)is OrthoMemory else entry
            mask=sl.slot.mask
            if sl.key[:5]==prefix and sl.key[6]==to_role and mask&cue.mask:
                if mask not in metric_cache:metric_cache[mask]=_metric(cue,mask,level_weight)
                m=metric_cache[mask]
                if m is not None and m[2]>=min_coverage:
                    slots.append((sl,offset,m))
            offset+=sl.count
        if slots:
            eligible+=len(slots)
            pages.append((min(1.-m[2] for sl,offset,m in slots),i,page,slots))
    if not prune and len(pages)>max_pages:return finish("budget")
    if prune:pages.sort(key=lambda t:(t[0],t[1]))
    hits=[];decoded=0
    for lower,_,page,slots in pages:
        if prune and len(hits)>=top_k:
            ranked=heapq.nsmallest(top_k,hits,key=lambda h:(h.distance,-h.coverage,h.address))
            # Strict bound includes top-k cutoff AND entire ambiguity window,
            # plus conservative numeric slack for exact ties.
            cutoff=max(ranked[top_k-1].distance,ranked[0].distance+max(min_margin,1e-8))
            if lower>cutoff+1e-9:continue
        if decoded>=max_pages:return finish("budget",decoded_pages=decoded,eligible=eligible)
        decoded+=1
        if reference:
            fields=page.decode(memory.seed) if type(memory)is OrthoMemory else page.decode(memory.seed,charts)
            if fields is None:return finish("interference")
        else:
            try:idx=None if plan_entries is None else planned_indices(memory,page,plan_entries)
            except ValueError:return finish("bad_index_plan")
            coeff=page.coefficients(memory.seed) if type(memory)is OrthoMemory else page.coefficients(memory.seed,indices=idx)
            if coeff is None:return finish("interference")
        try:
            if not reference and vectorized:
                hits.extend(_score_many(coeff,slots,charts,chart_metrics))
            else:
                for sl,offset,m in slots:
                    if reference:score,coverage,n=distance(cue,fields[sl.key],level_weight)
                    else:score,coverage,n=_score(coeff[offset:offset+sl.count],sl,charts,m,chart_metrics)
                    hits.append(Hit(sl.key,score,coverage,n,sl.slot.proof))
        except (ValueError,KeyError,FloatingPointError):return finish("interference")
    if not memory.current() or not memory.content_current() or memory._validated_generation!=memory.generation:return finish("stale")
    # A numerical near-tie needs deterministic stable ordering with the
    # actual score. Exact rank parity is checked within tolerance in tests;
    # candidate-only policy abstains within min_margin.
    hits=tuple(sorted(hits,key=lambda h:(h.distance,-h.coverage,h.address)))
    if not hits:return finish("unknown",decoded_pages=decoded)
    best=hits[0]
    # Conservative guard around decision boundaries: FP64-equivalent algebra
    # does not certify the same binary decision when a gap is near threshold.
    eps=1e-10
    ties=sum(x.distance-best.distance<=max(min_margin,1e-8)+2*eps for x in hits)
    status=("distance_abstain" if best.distance>max_score-eps else "ambiguous" if ties>1 else "candidate_only")
    return finish(status,hits=hits[:top_k],candidate=best.address if status=="candidate_only" else None,
                  eligible=eligible,decoded_pages=decoded,tied=ties)
