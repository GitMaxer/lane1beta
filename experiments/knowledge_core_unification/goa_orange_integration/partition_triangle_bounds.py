"""Detached local partition metric bounds preserving partial triangle geometry."""
from dataclasses import dataclass,field
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .contrastive_orientation import ContrastiveOrientation
from .directed_score_bounds import PreparedDirectedScore
from .fast_directed_score_bounds import fast_bounds
from .triangular_facet_geometry import TriangleEnvelope
from .partition_local_metric import PartitionLocalMetric
from .partition_joint_bounds import bound_partition_joint
from .partition_score_bounds import ratio_bounds_fast,DecimalRatioReference,_winner

@dataclass(frozen=True)
class PartitionTriangleBounds:
    axis_pair_winner:int|None
    axis_score_winner:int|None
    axis_pair_possible:tuple
    axis_pair_width:float
    triangle_lower:tuple
    triangle_upper:tuple
    triangle_pair_lower:tuple
    triangle_pair_upper:tuple
    triangle_score_winner:int|None
    triangle_pair_winner:int|None
    triangle_pair_possible:tuple
    reference_checks:int
    logical_bits:int
    execution_permitted:bool=field(default=False,init=False)

def _prepare(weights,mean,scale):
    D=len(weights);m=ContrastiveOrientation('raw_diagonal','source','target',D,tuple(map(float,weights)),.01,1,True)
    return PreparedDirectedScore(m,np.zeros(D),mean,scale)

def _vertices(cells,mean,scale,prepared):
    D=len(mean);d=D//2
    v=(np.stack([c.vertices for c in cells])@_SIMPLEX-np.asarray(mean).reshape(1,d,1,2))/np.asarray(scale).reshape(1,d,1,2)
    sizes=np.max(abs(v),axis=2)
    err=2*np.asarray(tuple(map(float,prepared.yerr))).reshape(1,d,2)+128*np.finfo(float).eps*np.maximum(1.,sizes)
    lo=np.nextafter(v.min(2)-err,-np.inf).reshape(len(cells),D);hi=np.nextafter(v.max(2)+err,np.inf).reshape(len(cells),D)
    return v,sizes,err,lo,hi

def partition_triangle_bounds(model,query_cell,target_cells,query_mean,query_scale,target_mean,target_scale,*,verify_pair=True):
    if type(model)is not PartitionLocalMetric or type(query_cell)is not TriangleEnvelope or type(target_cells)is not tuple or not 1<=len(target_cells)<=64 or any(type(c)is not TriangleEnvelope for c in target_cells)or type(verify_pair)is not bool:
        raise ValueError('explicit detached partition model and triangle inventory')
    D=model.dimension;d=D//2;n=len(target_cells)
    if D%2 or len(query_cell.depths)!=d or any(len(c.depths)!=d for c in target_cells):raise ValueError('compatible local simplex dimension')
    means=tuple(np.asarray(v,dtype=float)for v in (query_mean,query_scale,target_mean,target_scale))
    if any(v.shape!=(D,)or not np.isfinite(v).all()for v in means)or (means[1]<=0.).any()or(means[3]<=0.).any():raise ValueError('bounded normalization')
    qm,qs,tm,ts=means
    q=np.asarray(model.coefficients);w=q[:D].reshape(d,2);P=q[D:].reshape(D,D)
    if (P<0.).any()or not np.isfinite(q).all()or abs(q).max()>8.00000001:raise ValueError('bounded positive target metric')
    qp=_prepare(np.ones(D),qm,qs);tp=_prepare(np.ones(D),tm,ts)
    qv,qsize,qerr,ql,qh=_vertices((query_cell,),qm,qs,qp)
    tv,tsize,terr,tl,th=_vertices(target_cells,tm,ts,tp)
    # Strong control uses same cell inventory; only loses facet correlation.
    axis=bound_partition_joint(model,ql[0],qh[0],tl,th,verify_pair=verify_pair)
    qv=qv[0];qsize=qsize[0];qerr=qerr[0]
    # Every active partition row is a nonnegative quadratic on target facets.
    rows=tuple(fast_bounds(_prepare(k,tm,ts),target_cells)for k in P)
    Vlo=np.stack([z.lower for z in rows],axis=1);Vhi=np.stack([z.upper for z in rows],axis=1)
    logslo=np.r_[ql[0,:-1],0.];logshi=np.r_[qh[0,:-1],0.]
    a,_=ratio_bounds_fast(logslo,logshi,Vlo);_,b=ratio_bounds_fast(logslo,logshi,Vhi)
    # Exact ideal bilinear extrema occur at triangle vertices on BOTH sides.
    L=-2*np.einsum('fqi,nfvi,fi->nfqv',qv,tv,w)
    Llo=L.min(-1);Lhi=L.max(-1)
    bilinear_lo=Llo.min(-1).sum(-1)/D;bilinear_hi=Lhi.max(-1).sum(-1)/D
    # Account for environmental simplex-input tolerance, normalization and
    # finite arithmetic in both vertex sets. Product error is conservative.
    error=2*np.sum(abs(w)[None]*((qsize+qerr)[None]*terr+tsize*qerr[None]),axis=(1,2))/D
    magnitude=2*np.sum(abs(w)[None]*(qsize+qerr)[None]*(tsize+terr),axis=(1,2))/D
    extra=error+(2e-10+128*D*D*np.finfo(float).eps)*np.maximum(1.,magnitude)
    scorelo=np.nextafter(a+bilinear_lo-extra,-np.inf);scorehi=np.nextafter(b+bilinear_hi+extra,np.inf)
    # Common actual query triangle vertex within each facet for a directed gap.
    # Both candidate target vertices independent, so min/max per q vertex then
    # extremum over the three q vertices is exact ideal bilinear bound.
    PL=(Llo[:,None]-Lhi[None,:]).min(-1).sum(-1)/D
    PH=(Lhi[:,None]-Llo[None,:]).max(-1).sum(-1)/D
    vp=(Vlo[:,None,:]-Vhi[None,:,:]).reshape(n*n,D);vh=(Vhi[:,None,:]-Vlo[None,:,:]).reshape(n*n,D)
    vl,_=ratio_bounds_fast(logslo,logshi,vp);_,vu=ratio_bounds_fast(logslo,logshi,vh)
    pair_extra=extra[:,None]+extra[None,:]+2e-10*np.maximum(1.,abs(PL)+abs(PH))
    pairlo=np.nextafter(vl.reshape(n,n)+PL-pair_extra,-np.inf);pairhi=np.nextafter(vu.reshape(n,n)+PH+pair_extra,np.inf)
    np.fill_diagonal(pairlo,0.);np.fill_diagonal(pairhi,0.)
    win=next((i for i in range(n)if all(i==j or pairhi[i,j]<0. for j in range(n))),None);checks=0
    if win is not None and verify_pair:
        ref=DecimalRatioReference(logslo,logshi)
        for j in range(n):
            if j==win:continue
            checks+=1;_,h=ref.bounds(vh[win*n+j])
            if not np.nextafter(h+PH[win,j]+pair_extra[win,j],np.inf)<0.:win=None;break
    possible=tuple(i for i in range(n)if not any(i!=j and pairlo[i,j]>0. for j in range(n)))
    mask=~np.eye(n,dtype=bool);axiswidth=np.asarray(axis.pair_upper)-np.asarray(axis.pair_lower)
    return PartitionTriangleBounds(axis.pair_winner,axis.ratio_winner,axis.pair_possible,float(axiswidth[mask].mean())if n>1 else 0.,
        tuple(map(float,scorelo)),tuple(map(float,scorehi)),tuple(tuple(map(float,z))for z in pairlo),tuple(tuple(map(float,z))for z in pairhi),
        _winner(scorelo,scorehi),win,possible,checks+axis.reference_checks,query_cell.logical_bits+sum(c.logical_bits for c in target_cells))
