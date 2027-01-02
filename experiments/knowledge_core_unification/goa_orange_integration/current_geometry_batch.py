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
from .current_phase_image import _pair_preflight,_pair_from_scope
from .multi_scope_phase_expression import (_raw_scoped_atom_bytes,_preflight as _scoped_preflight,
    issue_multi_scope_phase_expression)
from .quantized_facet_wire import _scope_sha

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
class PhasePairPlan:
    spec:object
    request:object
    basis_a:object
    basis_b:object
    depths:tuple
    ratio:tuple=(1,1)
    missing:str='free'
    engine:str='vectorized'

@dataclass(frozen=True)
class MultiScopePhasePlan:
    convention:str
    planes:int
    atoms:tuple
    query_terms:tuple
    candidate_terms:tuple
    missing:str='free'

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
    if type(p)is MultiScopePhasePlan:return _raw_scoped_atom_bytes(p.atoms)
    if type(p)is PhasePairPlan:
        if type(p.spec)is not RegionSpec or type(p.request)is not FacetRequest or type(p.request.packet)is not bytes:raise ValueError('typed explicit phase pair inventory')
        return len(p.request.packet)+sum(len(q)for q in p.spec.packets)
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

def _legacy_binding_row(r):
    return dict(recipe=r.recipe_sha,model=r.model_sha,status=r.status,decision=getattr(r,'decision_sha',None),
                rows=tuple((x.source.frame_sha,getattr(x,'decision_sha',None),getattr(x,'binding_sha',None),x.reason)for x in r.rows))

def execute_current_geometry_batch(body,*,namespace,plans,max_reads=4096):
    if type(plans)is not tuple or not 1<=len(plans)<=8 or type(max_reads)is not int or not 1<=max_reads<=4096:raise ValueError('bounded heterogeneous geometry plan')
    if sum(_raw_plan_bytes(p)for p in plans)>16<<20:raise ValueError('global raw packet cap')
    args=[];statuses=[];packets=set();extended=False
    def refused(status):return CurrentGeometryBatch(status,(),0,0,0,0,0,0,None)
    for p in plans:
        if type(p)is CompactMixedPlan:
            if type(p.precision)is not tuple or (p.weights is not None and type(p.weights)is not tuple):raise ValueError('immutable declared compact plan')
            _compact_policy(p.spec,p.precision,p.codec,p.missing,p.mode,p.engine,p.max_solver_calls)
            scope,*_= _prepare_mixed_scope(body,namespace,p.spec,p.positive,p.exclusions,p.candidates,p.weights,max_reads)
            kw=dict(namespace=namespace,spec=p.spec,positive=p.positive,exclusions=p.exclusions,candidates=p.candidates,precision=p.precision,codec=p.codec,missing=p.missing,mode=p.mode,engine=p.engine,weights=p.weights,max_solver_calls=p.max_solver_calls,max_reads=max_reads)
            args.append(('legacy',observed_compact_mixed_intersection,kw,None))
            statuses.append(scope.status);packets.update(scope.packets.values())
        elif type(p)is PhaseRankPlan:
            if type(p.depths)is not tuple:raise ValueError('immutable declared phase plan')
            scope,*_=_rank_preflight(body,namespace,p.spec,p.query,p.candidates,p.basis,p.depths,p.ratio,p.k,p.missing,p.refine_exact,p.max_exact_rows,max_reads)
            kw=dict(namespace=namespace,spec=p.spec,query=p.query,candidates=p.candidates,basis=p.basis,depths=p.depths,ratio=p.ratio,k=p.k,missing=p.missing,refine_exact=p.refine_exact,max_exact_rows=p.max_exact_rows,max_reads=max_reads)
            args.append(('legacy',observed_phase_ranking,kw,None))
            statuses.append(scope.status);packets.update(scope.packets.values())
        elif type(p)is PhasePairPlan:
            if type(p.depths)is not tuple:raise ValueError('immutable declared phase pair plan')
            scope,k,m,n=_pair_preflight(body,namespace,p.spec,p.request,p.basis_a,p.basis_b,p.depths,p.ratio,p.missing,p.engine)
            request=scope.ref_wire(p.request)
            identity=sha256(encode(dict(version='goa.batch-phase-pair-plan.v1',namespace=namespace,scope=_scope_sha(namespace,p.spec),
                    request=request,basis_a=p.basis_a.digest,basis_b=p.basis_b.digest,depths=tuple(map(int,k)),ratio=(m,n),missing=p.missing,engine=p.engine))).hexdigest()
            args.append(('pair',p,None,identity));extended=True
            statuses.append(scope.status);packets.update(scope.packets.values())
        elif type(p)is MultiScopePhasePlan:
            if any(type(a.depths)is not tuple for a in p.atoms):raise ValueError('immutable declared scoped phase plan')
            limit=min(max_reads,128)
            keys,_,_,_,_,_,recipe,status=_scoped_preflight(body,namespace,p.convention,p.planes,p.atoms,p.query_terms,p.candidate_terms,p.missing,limit)
            kw=dict(namespace=namespace,convention=p.convention,planes=p.planes,atoms=p.atoms,query_terms=p.query_terms,candidate_terms=p.candidate_terms,missing=p.missing,max_reads=limit)
            args.append(('scoped',issue_multi_scope_phase_expression,kw,recipe));extended=True
            statuses.append(status);packets.update(v[5]for v in keys.values())
        else:raise ValueError('unknown explicit geometry operation')
    # Every explicit plan preflight finishes before any source access.
    if any(s!='ready'for s in statuses):return refused(next(s for s in statuses if s!='ready'))
    if len(packets)>max_reads:return refused('insufficient_global_read_budget')
    pool=_CurrentFramePool(body,namespace,packets)
    try:
        results=[];bound=[];logical_calls=logical_bytes=0
        for kind,func,kw,identity in args:
            if kind=='pair':
                p=func
                scope,k,m,n=_pair_preflight(body,namespace,p.spec,p.request,p.basis_a,p.basis_b,p.depths,p.ratio,p.missing,p.engine,pool)
                r=_pair_from_scope(scope,k,m,n,p.request,p.basis_a,p.basis_b,p.missing,p.engine)
                # Individual pair returns None on refused source/precision.
                # Preserve that exact result; scope records actual attempted
                # logical source accounting even when there is no receipt.
                logical_calls+=scope.source_calls;logical_bytes+=scope.source_bytes
                bound.append(dict(kind='phase_pair',plan=identity,status='refused'if r is None else 'current',
                                  decision=None if r is None else r.binding_sha,
                                  logical_calls=scope.source_calls,logical_bytes=scope.source_bytes))
            else:
                r=func(body,**kw,_pool=pool)
                logical_calls+=r.source_calls;logical_bytes+=r.source_bytes
                if kind=='legacy':bound.append(_legacy_binding_row(r))
                else:bound.append(dict(kind='multi_scope_phase',plan=identity,recipe=r.recipe_sha,bases=r.basis_sha,
                                       sources=r.source_sha,model=r.model_sha,status=r.status,decision=r.decision_sha))
            results.append(r)
        pool.guard()
        # Existing two-op batch preserves its v1 binding exactly. Extended
        # operations add explicit plan/result tags, including refused pairs.
        binding=sha256(encode(dict(version='goa.current-geometry-batch.v2'if extended else 'goa.current-geometry-batch.v1',namespace=namespace,
            results=tuple(bound),current_frames=tuple(sorted((sha256(p).hexdigest(),v[1])for p,v in pool.frames.items())),
            calls=pool.source_calls,bytes=pool.source_bytes))).hexdigest()
        return CurrentGeometryBatch('current_explicit_batch',tuple(results),pool.source_calls,pool.source_bytes,pool.source_inspected,pool.serializations,logical_calls,logical_bytes,binding)
    finally:pool.close()
