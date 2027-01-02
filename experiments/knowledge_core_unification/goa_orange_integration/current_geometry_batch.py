"""Call-local heterogeneous GOA geometry plan; no persistent source cache."""
from dataclasses import dataclass,field
from hashlib import sha256
from ..hkb.contract import encode
from .current_facet_scope import _CurrentFramePool
from ..goa_orange.cross_space import RegionSpec
from .observed_facet_bounds import FacetRequest
from .observed_mixed_atlas import MixedGroup
from .observed_constraint_atlas import AnchorComparison
from .observed_ball_atlas import AnchorBall
from .observed_mixed_atlas import _prepare_mixed_scope
from .observed_compact_mixed_atlas import _compact_policy,observed_compact_mixed_intersection
from .current_phase_ranking import _rank_preflight,observed_phase_ranking

@dataclass(frozen=True)
class CompactMixedPlan:
    spec:object
    positive:object
    candidates:tuple
    precision:tuple
    exclusions:tuple=()
    codec:str='triangle'
    missing:str='free'
    mode:str='independent'
    engine:str='vectorized'
    weights:tuple|None=None
    max_solver_calls:int=256

@dataclass(frozen=True)
class PhaseRankPlan:
    spec:object
    query:object
    candidates:tuple
    basis:object
    depths:tuple
    ratio:tuple=(1,1)
    k:int=5
    missing:str='free'
    refine_exact:bool=True
    max_exact_rows:int=256

@dataclass(frozen=True)
class CurrentGeometryBatch:
    status:str
    results:tuple
    actual_calls:int
    actual_source_bytes:int
    actual_source_inspected:int
    frame_serializations:int
    logical_calls:int
    logical_source_bytes:int
    binding_sha:str|None
    execution_permitted:bool=field(default=False,init=False)

def _raw_plan_bytes(p):
    # Bound entire caller-declared packet inventory before parsing any plan.
    if type(p) not in (CompactMixedPlan,PhaseRankPlan)or type(p.spec)is not RegionSpec or type(p.candidates)is not tuple or not 1<=len(p.candidates)<=256:raise ValueError('bounded explicit batch plan inventory')
    refs=list(p.candidates)
    if type(p)is PhaseRankPlan:refs.append(p.query)
    else:
        if type(p.exclusions)is not tuple or len(p.exclusions)>8:raise ValueError('bounded batch groups')
        for g in (p.positive,*p.exclusions):
            if type(g)is not MixedGroup or type(g.comparisons)is not tuple or type(g.balls)is not tuple or not 1<=len(g.comparisons)<=15 or not 1<=len(g.balls)<=16:raise ValueError('bounded batch mixed group')
            for c in g.comparisons:
                if type(c)is not AnchorComparison:raise ValueError('typed comparison')
                refs.extend((c.near,c.far))
            for b in g.balls:
                if type(b)is not AnchorBall:raise ValueError('typed ball')
                refs.append(b.center)
                if b.radius_from is not None:refs.append(b.radius_from)
    if any(type(r)is not FacetRequest or type(r.packet)is not bytes for r in refs)or any(type(p)is not bytes for p in p.spec.packets):raise ValueError('typed batch source packet')
    return sum(len(r.packet)for r in refs)+sum(len(q)for q in p.spec.packets)

def execute_current_geometry_batch(body,*,namespace,plans,max_reads=4096):
    if type(plans)is not tuple or not 1<=len(plans)<=8 or type(max_reads)is not int or not 1<=max_reads<=4096:raise ValueError('bounded heterogeneous geometry plan')
    if sum(_raw_plan_bytes(p)for p in plans)>16<<20:raise ValueError('global raw packet cap')
    scopes=[];args=[]
    def refused(status):return CurrentGeometryBatch(status,(),0,0,0,0,0,0,None)
    for p in plans:
        if type(p)is CompactMixedPlan:
            if type(p.precision)is not tuple or (p.weights is not None and type(p.weights)is not tuple):raise ValueError('immutable declared compact plan')
            _compact_policy(p.spec,p.precision,p.codec,p.missing,p.mode,p.engine,p.max_solver_calls)
            scope,*_= _prepare_mixed_scope(body,namespace,p.spec,p.positive,p.exclusions,p.candidates,p.weights,max_reads)
            kw=dict(namespace=namespace,spec=p.spec,positive=p.positive,exclusions=p.exclusions,candidates=p.candidates,precision=p.precision,codec=p.codec,missing=p.missing,mode=p.mode,engine=p.engine,weights=p.weights,max_solver_calls=p.max_solver_calls,max_reads=max_reads)
            args.append((observed_compact_mixed_intersection,kw))
        elif type(p)is PhaseRankPlan:
            if type(p.depths)is not tuple:raise ValueError('immutable declared phase plan')
            scope,*_=_rank_preflight(body,namespace,p.spec,p.query,p.candidates,p.basis,p.depths,p.ratio,p.k,p.missing,p.refine_exact,p.max_exact_rows,max_reads)
            kw=dict(namespace=namespace,spec=p.spec,query=p.query,candidates=p.candidates,basis=p.basis,depths=p.depths,ratio=p.ratio,k=p.k,missing=p.missing,refine_exact=p.refine_exact,max_exact_rows=p.max_exact_rows,max_reads=max_reads)
            args.append((observed_phase_ranking,kw))
        else:raise ValueError('unknown explicit geometry operation')
        scopes.append(scope)
    # Every explicit plan preflight finishes before any source access.
    if sum(sum(len(r.packet)for r in s.packets)+sum(len(p)for p in s.spec.packets)for s in scopes)>16<<20:raise ValueError('global raw packet cap')
    if any(s.status!='ready'for s in scopes):return refused(next(s.status for s in scopes if s.status!='ready'))
    packets=set(p for s in scopes for p in s.packets.values())
    if len(packets)>max_reads:return refused('insufficient_global_read_budget')
    pool=_CurrentFramePool(body,namespace,packets)
    try:
        results=tuple(func(body,**kw,_pool=pool)for func,kw in args)
        pool.guard()
        logical_calls=sum(r.source_calls for r in results);logical_bytes=sum(r.source_bytes for r in results)
        # Bind ordered model and output geometry; the per-plan proof is
        # unchanged, pooled physical accounting separately declared.
        binding=sha256(encode(dict(version='goa.current-geometry-batch.v1',namespace=namespace,
            results=tuple(dict(recipe=r.recipe_sha,model=r.model_sha,status=r.status,decision=getattr(r,'decision_sha',None),
                               rows=tuple((x.source.frame_sha,getattr(x,'decision_sha',None),getattr(x,'binding_sha',None),x.reason)for x in r.rows))for r in results),
            current_frames=tuple(sorted((sha256(p).hexdigest(),v[1])for p,v in pool.frames.items())),
            calls=pool.source_calls,bytes=pool.source_bytes))).hexdigest()
        return CurrentGeometryBatch('current_explicit_batch',results,pool.source_calls,pool.source_bytes,pool.source_inspected,pool.serializations,logical_calls,logical_bytes,binding)
    finally:pool.close()
