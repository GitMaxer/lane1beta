"""R36 jointly feasible controlled missing worlds and independent oracle."""
from __future__ import annotations
from dataclasses import dataclass,field
from fractions import Fraction as F
import time
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from ..goa_orange_integration.triangular_facet_geometry import TriangleEnvelope,triangular_envelope
from ..goa_orange_integration.triangular_facet_wire import encode_triangle_wire
from ..goa_orange_integration.directed_score_bounds import PreparedDirectedScore,_poly,_f,_U,_TINY,_outward
from ..goa_orange_integration.fast_directed_score_bounds import fast_bounds
from ..goa_orange_integration.prepared_facet_metric import _validate
from .joint_source_model import D,FACES,center_model,coordinate_box,combined_bounds
from .convex_hypothetical_minimum import float_barycentric
from .explicit_coupled_source import ExplicitSyntheticCoupledSource,groups_with_singletons
from .coupled_simplex_quadratic import group_extrema,independent_group_extrema,mapped_barycentric

@dataclass(frozen=True)
class CoupledWitnessResult:
    status:str
    certified:bool
    pairs:tuple
    best_points:tuple
    worst_points:tuple
    best_latents:tuple
    worst_latents:tuple
    current_law_scope_sha:str
    center_evaluations:int
    pair_evaluations:int
    hypothetical_packet_bytes:int
    local_numeric_bytes:int
    law_full_audit_bytes:int
    law_known_prefix_bytes:int
    qualification_cpu_ms:float
    proof_cpu_ms:float
    synthetic_explicit:bool=field(default=True,init=False)
    execution_permitted:bool=field(default=False,init=False)

def _mixed(known,groups):
    return any(np.any(np.any(known[:,list(f)],axis=1)&~np.all(known[:,list(f)],axis=1))for f,_ in groups)
def _legal_world(world,known,groups):
    if type(world)is not tuple or len(world)!=len(known):return False
    for i,row in enumerate(world):
        if type(row)is not tuple or len(row)!=FACES:return False
        for j,v in enumerate(row):
            if known[i,j]:
                if v is not None:return False
            else:
                if type(v)is not tuple or len(v)!=3 or not all(np.isfinite(v))or any(z<0. or z>1. for z in v)or abs(sum(v)-1.)>1e-12:return False
        for facets,perms in groups:
            if len(facets)>1 and not known[i,facets[0]]:
                q=row[facets[0]]
                for f,p in zip(facets,perms,strict=True):
                    if row[f]!=mapped_barycentric(q,p):return False
    return True

def _construct(known,groups,extrema):
    best=[];worst=[];bl=[];wl=[]
    for i,k in enumerate(known):
        b=[None]*FACES;w=[None]*FACES;blat=[];wlat=[]
        for (facets,perms),e in zip(groups,extrema,strict=True):
            if k[facets[0]]:
                blat.append(None);wlat.append(None);continue
            qb=float_barycentric(e.best);qw=float_barycentric(e.worst)
            blat.append(qb);wlat.append(qw)
            for f,p in zip(facets,perms,strict=True):
                b[f]=mapped_barycentric(qb,p);w[f]=mapped_barycentric(qw,p)
        best.append(tuple(b));worst.append(tuple(w));bl.append(tuple(blat));wl.append(tuple(wlat))
    best=tuple(best);worst=tuple(worst)
    if not _legal_world(best,known,groups)or not _legal_world(worst,known,groups):raise AssertionError('hypothetical world violates explicit coupling')
    return best,worst,tuple(bl),tuple(wl)

def _augment(cells,known,world):
    out=[]
    for i,c in enumerate(cells):
        p=np.full((FACES,3),np.nan);d=list(c.depths);code=list(c.codes)
        for j in np.flatnonzero(~known[i]):p[j]=world[i][j]
        missing=triangular_envelope(p,np.where(known[i],0,16).astype(int),engine='vectorized')
        for j in np.flatnonzero(~known[i]):j=int(j);d[j]=16;code[j]=missing.codes[j]
        out.append(TriangleEnvelope(tuple(d),tuple(code),engine='vectorized'))
    return tuple(out)

def prove_coupled(owner,receipt,cells,x,theta,rad,max_ref,mean,scale):
    if type(owner)is not ExplicitSyntheticCoupledSource:raise ValueError('only controlled explicit synthetic law source supported')
    q=owner.qualify(receipt,cells);known=np.asarray(q.known);available=np.asarray(q.available);n=len(known);groups=groups_with_singletons(q.groups);st=time.process_time_ns()
    def result(status,cert=False,pairs=(),best=(),worst=(),bl=(),wl=(),ce=0,pe=0,wb=0,local=0):
        return CoupledWitnessResult(status,cert,pairs,best,worst,bl,wl,receipt.scope_sha,ce,pe,wb,local,q.full_audit_bytes,q.known_prefix_bytes,q.qualification_cpu_ms,(time.process_time_ns()-st)/1e6)
    if not available.all():return result('unavailable_candidate')
    if known.all():return result('full_observed_no_witness')
    if _mixed(known,groups):return result('mixed_observed_coupling_unsupported')
    prep=PreparedDirectedScore(center_model(theta,receipt.source_view,receipt.target_view),x,mean,scale)
    ext=tuple(group_extrema(prep,f,p)for f,p in groups);best,worst,bl,wl=_construct(known,groups,ext)
    aug=_augment(q.cells,known,worst)+_augment(q.cells,known,best)
    b=fast_bounds(prep,aug);lo,hi=coordinate_box(prep,aug);z=combined_bounds(x,theta,rad,max_ref,b.lower,b.upper,b.facet_width,lo,hi,np.ones(2*n,bool))
    gap=np.asarray(z.shared_gap_lower);pairs=[]
    for i in range(n):
        choices=[j for j in range(n)if j!=i and gap[i,n+j]>0.]
        if choices:
            j=max(choices,key=lambda j:(gap[i,n+j],-j));pairs.append((i,j,float(gap[i,n+j])))
    wb=sum(len(encode_triangle_wire(c))for c in aug);local=wb+lo.nbytes+hi.nbytes+gap.nbytes+2*n*FACES*3*8
    cert=len(pairs)==n
    return result('coupled_irreducible_missing_ambiguity'if cert else'coupled_unresolved',cert,tuple(pairs),best,worst,bl,wl,2*n,(2*n)**2,wb,local)

@dataclass(frozen=True)
class CoupledDirectOracle:
    status:str
    lower:tuple
    upper:tuple
    winner:int|None
    execution_permitted:bool=field(default=False,init=False)

def direct_coupled_oracle(known_points,known,available,groups,x,t,mean,scale,source_view,target_view):
    """Independent exact group extrema on original observed known values."""
    p=np.asarray(known_points,np.float64);k=np.asarray(known);a=np.asarray(available);n=len(p)
    if p.shape!=(n,FACES,3)or k.shape!=(n,FACES)or k.dtype!=np.bool_ or a.shape!=(n,)or a.dtype!=np.bool_ or np.any(np.isfinite(p[~k]))or not np.isfinite(p[k]).all():raise ValueError('oracle must exclude hidden actual values')
    kk,_=_validate(p)
    if not np.array_equal(kk,k):raise ValueError('observed oracle simplex mask changed')
    if not a.all():return CoupledDirectOracle('unavailable_candidate',(),(),None)
    group=groups_with_singletons(groups)
    if _mixed(k,group):return CoupledDirectOracle('mixed_observed_coupling_unsupported',(),(),None)
    # Verify exact observed groups independently of source-law receipt.
    for i,row in enumerate(p):
        for facets,perms in group:
            if len(facets)>1 and k[i,facets[0]]:
                q=row[facets[0]]
                if any(row[f].tobytes()!=q[list(v)].tobytes()for f,v in zip(facets,perms,strict=True)):raise ValueError('observed group violates explicit coupling')
    prep=PreparedDirectedScore(center_model(t,source_view,target_view),x,mean,scale);full=TriangleEnvelope((0,)*FACES,(0,)*FACES,engine='vectorized');verts=prep.facet_vertices(full)
    ge=tuple(independent_group_extrema(prep,f,v)for f,v in group);mean=np.asarray(mean);scale=np.asarray(scale);out=[]
    for row,seen in zip(p,k):
        low=high=prep.constant;pad=F(0);B=[F(0)]*D
        for (facets,_),g in zip(group,ge,strict=True):
            if not seen[facets[0]]:low+=g[0];high+=g[1]
            for j in facets:
                aa=prep.a[2*j:2*j+2];ll=prep.l[2*j:2*j+2]
                if seen[j]:
                    y=(row[j]@_SIMPLEX-mean[2*j:2*j+2])/scale[2*j:2*j+2];y=tuple(map(_f,y));v=_poly(y,aa,ll);low+=v;high+=v
                    B[2*j:2*j+2]=list(map(abs,y))
                else:
                    for c in range(2):
                        ix=2*j+c;sz=max(abs(v[c])for v in verts[j]);err=prep.yerr[ix]
                        pad+=abs(ll[c])*err+aa[c]*(2*sz*err+err*err);B[ix]=sz+err
        mag=sum((2*abs(prep.theta[i*D+j]*prep.x[i])*B[j]for i in range(D)for j in range(D)),F(0))+sum((v*b*b for v,b in zip(prep.a,B)),F(0))
        count=32+8*D*D;gamma=count*_U/(1-count*_U);pad+=gamma*max(F(1),mag)+_TINY
        out.append((_outward((low-pad)/D,-1),_outward((high+pad)/D,1)))
    lo,hi=zip(*out);winner=None;i=int(np.argmin(hi))
    if all(i==j or hi[i]<lo[j]for j in range(n)):winner=i
    return CoupledDirectOracle('coupled_numeric_oracle',tuple(lo),tuple(hi),winner)

def validate_coupled_pairs(known_points,known,groups,result,x,t,mean,scale,source_view,target_view):
    """Independent actual observed + explicitly feasible synthetic audit."""
    p=np.asarray(known_points,np.float64);k=np.asarray(known);g=groups_with_singletons(groups)
    if p.shape!=(len(k),FACES,3)or np.any(np.isfinite(p[~k]))or not np.isfinite(p[k]).all()or not _legal_world(result.best_points,k,g)or not _legal_world(result.worst_points,k,g):raise ValueError('nonlegal coupling witness audit')
    best=p.copy();worst=p.copy()
    for i,j in zip(*np.where(~k)):
        best[i,j]=result.best_points[i][j];worst[i,j]=result.worst_points[i][j]
    for world in (best,worst):
        for facets,perms in g:
            if len(facets)>1:
                latent=world[:,facets[0]]
                if any(world[:,f].tobytes()!=latent[:,list(q)].tobytes()for f,q in zip(facets,perms,strict=True)):raise AssertionError('jointly infeasible completed world')
    m=center_model(t,source_view,target_view);b=m.score(np.asarray(x)[None,:],((best@_SIMPLEX).reshape(len(p),D)-mean)/scale,source_view=source_view,target_view=target_view)[0];w=m.score(np.asarray(x)[None,:],((worst@_SIMPLEX).reshape(len(p),D)-mean)/scale,source_view=source_view,target_view=target_view)[0]
    gaps=tuple(float(w[i]-b[j])for i,j,_ in result.pairs)
    if not all(v>=l>0. for v,(_,_,l)in zip(gaps,result.pairs,strict=True)):raise AssertionError('coupled constructive gap invalid under true model')
    return gaps
