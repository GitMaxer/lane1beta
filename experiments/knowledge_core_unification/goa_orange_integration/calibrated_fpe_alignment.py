"""G97: post-selection independent-group residual envelope, not target authority."""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..hkb.contract import Query,encode
from ..goa_orange.cross_space import _SIMPLEX
from .current_facet_scope import _CurrentFacetScope,_CurrentFramePool
from .current_fpe_alignment import (FPEAlignmentProof,FPEAnchorPair,_prepare,_groups,
                                    fit_current_fpe_alignment,_project_from_current)

@dataclass(frozen=True)
class ResidualAlignmentProof:
    alignment:FPEAlignmentProof
    residual_pairs:tuple
    alpha:tuple
    support:tuple
    closure:tuple
    group_scores:tuple
    order_rank:int
    radius:float
    binding_sha:str
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class ResidualCalibration:
    status:str
    proof:ResidualAlignmentProof|None
    source_calls:int
    source_bytes:int
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class ResidualProjection:
    status:str
    source_projection:object
    residual_radius:float|None
    target_candidate_radii:tuple
    informative_planes:int
    binding_sha:str|None
    source_calls:int
    source_bytes:int
    exchangeability_verified:bool=field(default=False,init=False)
    target_authority:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

def _risk(alpha):
    if type(alpha)is not tuple or len(alpha)!=2 or any(type(v)is not int for v in alpha):raise ValueError('rational risk policy')
    num,den=alpha
    if not 0<num<den<=10000:raise ValueError('bounded rational risk policy')
    return num,den

def _witness(pair,px,py):
    return {('caller',pair.group),*(('actual',pin[2])for pin in (*px.pins,*py.pins))}

def _preflight(body,alignment,residual_pairs,alpha,max_reads):
    if type(alignment)is not FPEAlignmentProof or type(residual_pairs)is not tuple or not 1<=len(residual_pairs)<=64:
        raise ValueError('bounded additional paired residual inventory')
    a=alignment;_risk(alpha)
    if any(type(p)is not FPEAnchorPair or type(p.group)is not int or not 0<=p.group<2**31 for p in residual_pairs):
        raise ValueError('typed explicit residual pairs')
    support=(*a.fit,*a.cal)
    if len({p.left.anchor for p in (*support,*residual_pairs)})!=len(support)+len(residual_pairs) or len({p.left.identity for p in (*support,*residual_pairs)})!=len(support)+len(residual_pairs):
        raise ValueError('residual and model support endpoint overlap')
    if any((p.left.anchor,p.left.identity)!=(p.right.anchor,p.right.identity)for p in residual_pairs):
        raise ValueError('matching observed endpoint identity')
    # Aggregate raw input and inventories before source reads.
    if sum(len(r.packet)for p in (*support,*residual_pairs)for r in (p.left,p.right))+sum(len(pk)for s in a.specs for pk in s.packets)>16<<20:
        raise ValueError('aggregate residual support raw cap')
    _,model_scopes=_prepare(body,a.namespace,a.specs,a.basis_a,a.basis_b,a.fit,a.cal,a.permute,a.tolerance,max_reads)
    residual_scopes=tuple(_CurrentFacetScope(body,a.namespace,s,(),tuple(getattr(p,k)for p in residual_pairs),max_reads)for s,k in zip(a.specs,('left','right')))
    for side,k in enumerate(('left','right')):
        old=Query.parse(getattr(a.fit[0],k).packet).orientations[0]
        new=Query.parse(getattr(residual_pairs[0],k).packet).orientations[0]
        if (old.predicate,old.from_role,old.to_role)!=(new.predicate,new.from_role,new.to_role):raise ValueError('residual orientation differs from model')
    declared={pk for s in (*model_scopes,*residual_scopes) for pk in s.packets.values()}
    return support,model_scopes,residual_scopes,declared

def calibrate_fpe_residual(body,*,alignment,residual_pairs,alpha=(1,10),max_reads=4096):
    support,model_scopes,residual_scopes,declared=_preflight(body,alignment,residual_pairs,alpha,max_reads)
    if len(declared)>max_reads:return ResidualCalibration('insufficient_read_budget',None,0,0)
    if any(s.status!='ready'for s in (*model_scopes,*residual_scopes)):
        return ResidualCalibration(next(s.status for s in (*model_scopes,*residual_scopes)if s.status!='ready'),None,0,0)
    a=alignment
    pool=_CurrentFramePool(body,a.namespace,declared)
    try:
        actual=fit_current_fpe_alignment(body,namespace=a.namespace,specs=a.specs,basis_a=a.basis_a,basis_b=a.basis_b,fit=a.fit,cal=a.cal,permute=a.permute,tolerance=a.tolerance,max_reads=max_reads)
        pool.guard()
        def out(status,proof=None):return ResidualCalibration(status,proof,actual.source_calls+pool.source_calls,actual.source_bytes+pool.source_bytes)
        if actual.proof!=a:return out('stale_or_unqualified_alignment')
        scopes=tuple(_CurrentFacetScope(body,a.namespace,s,(),tuple(getattr(p,k)for p in residual_pairs),max_reads,pool)for s,k in zip(a.specs,('left','right')))
        witnesses=[_witness(p,px,py)for p,(_,_,px,py)in zip(support,a.support,strict=True)]
        residual=[];scores=[]
        perm=np.asarray(a.model.permutation);rotor=np.angle(np.asarray(a.model.rotor))/(2*np.pi)
        for p in residual_pairs:
            x,why,px=scopes[0].current(p.left);y,why2,py=scopes[1].current(p.right)
            if why is not None or why2 is not None or not np.isfinite(x).all()or not np.isfinite(y).all():return out('unqualified_residual_support')
            left=a.basis_a.matrix@(x@_SIMPLEX).ravel()+a.basis_a.bias
            right=a.basis_b.matrix@(y@_SIMPLEX).ravel()+a.basis_b.bias
            # Maximum over all planes = simultaneous per-row, then maximum per group.
            diff=np.abs(np.remainder(left[perm]+rotor-right+.5,1.)-.5)
            pad=(4e-10+2048*np.finfo(float).eps)*max(1.,float(np.max(np.abs(a.basis_a.matrix).sum(-1)+np.abs(a.basis_a.bias))),float(np.max(np.abs(a.basis_b.matrix).sum(-1)+np.abs(a.basis_b.bias))))
            scores.append(min(.5,float(diff.max())+pad))
            witnesses.append(_witness(p,px,py))
            residual.append((scopes[0].ref_wire(p.left),scopes[1].ref_wire(p.right),px,py))
        closure=tuple(map(int,_groups(witnesses)));n=len(support)
        if set(closure[:n])&set(closure[n:]):return out('residual_group_overlap')
        grouped={}
        for g,v in zip(closure[n:],scores,strict=True):grouped[g]=max(grouped.get(g,0.),v)
        gs=tuple(sorted(grouped.items()));m=len(gs)
        num,den=_risk(alpha);rank=((m+1)*(den-num)+den-1)//den
        radius=.5 if rank>m else sorted(v for g,v in gs)[rank-1]
        digest=sha256(encode(dict(version='goa.fpe-residual.v1',model=a.model_sha,risk=alpha,closure=closure,
                         support=tuple((l,r,px.frame_sha,py.frame_sha,px.pins,py.pins,px.role,py.role)for l,r,px,py in residual),
                         groups=gs,rank=rank,radius=radius))).hexdigest()
        proof=ResidualAlignmentProof(a,residual_pairs,alpha,tuple(residual),closure,gs,rank,radius,digest)
        pool.guard()
        return out('insufficient_calibration_groups' if rank>m else 'candidate_residual_envelope',proof)
    finally:pool.close()

def project_calibrated_fpe(body,*,proof,request,query_group,depths,missing='free',max_reads=4096):
    if type(proof)is not ResidualAlignmentProof or type(query_group)is not int or not 0<=query_group<2**31 or missing not in ('free','refuse'):
        raise ValueError('typed residual alignment projection')
    a=proof.alignment;k=np.asarray(depths);spec=a.specs[0]
    if k.shape!=(len(spec.labels),)or k.dtype.kind not in 'iu' or (k<0).any()or(k>16).any():raise ValueError('bounded source projection depth')
    k=k.astype(np.int64,copy=True)
    support,_,_,declared=_preflight(body,a,proof.residual_pairs,proof.alpha,max_reads)
    all_rows=(*support,*proof.residual_pairs)
    scope=_CurrentFacetScope(body,a.namespace,spec,(),(request,),max_reads)
    if request.anchor in {p.left.anchor for p in all_rows} or request.identity in {p.left.identity for p in all_rows} or query_group in {p.group for p in all_rows}:
        raise ValueError('query/support endpoint or declared group overlap')
    o=Query.parse(request.packet).orientations[0];prior=Query.parse(a.fit[0].left.packet).orientations[0]
    if (o.predicate,o.from_role,o.to_role)!=(prior.predicate,prior.from_role,prior.to_role):raise ValueError('query role orientation changed')
    if sum(len(p)for p in declared)+len(request.packet)+sum(len(pk)for s in a.specs for pk in s.packets)>16<<20:raise ValueError('aggregate calibrated projection cap')
    declared|=set(scope.packets.values())
    if len(declared)>max_reads:return ResidualProjection('insufficient_read_budget',None,None,(),0,None,0,0)
    if scope.status!='ready':return ResidualProjection(scope.status,None,None,(),0,None,0,0)
    pool=_CurrentFramePool(body,a.namespace,declared)
    try:
        current=calibrate_fpe_residual(body,alignment=a,residual_pairs=proof.residual_pairs,alpha=proof.alpha,max_reads=max_reads)
        pool.guard()
        def out(status):return ResidualProjection(status,None,None,(),0,None,current.source_calls+pool.source_calls,current.source_bytes+pool.source_bytes)
        if current.proof!=proof:return out('stale_or_unqualified_residual')
        scope=_CurrentFacetScope(body,a.namespace,spec,(),(request,),max_reads,pool)
        p,why,source=scope.current(request)
        if why is not None:return out('unqualified_query')
        support_groups={pin[2]for _,_,px,py in (*a.support,*proof.support)for pin in (*px.pins,*py.pins)}
        if support_groups&{pin[2]for pin in source.pins}:return out('query_witness_group_overlap')
        result=_project_from_current(a,scope,request,k,missing,p,why,source,current.source_calls+scope.source_calls,current.source_bytes+scope.source_bytes)
        if result.status!='numeric_phase_candidate_only':return out(result.status)
        radii=tuple(map(float,np.minimum(.5,np.asarray(result.radii)+proof.radius)))
        info=sum(v<.5 for v in radii)
        ident=sha256(encode(dict(version='goa.fpe-calibrated-projection.v1',cal=proof.binding_sha,source=result.binding_sha,group=query_group,radii=radii))).hexdigest()
        pool.guard()
        return ResidualProjection('candidate_target_envelope' if info else 'full_circle_abstention',result,proof.radius,radii,info,ident,current.source_calls+pool.source_calls,current.source_bytes+pool.source_bytes)
    finally:pool.close()
