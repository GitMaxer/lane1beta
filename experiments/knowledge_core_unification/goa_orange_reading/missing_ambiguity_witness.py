"""R29 constructive irreducible missing-cell ambiguity, detached numeric."""
from __future__ import annotations
from dataclasses import dataclass,field
import numpy as np
import time
from ..goa_orange_integration.directed_score_bounds import PreparedDirectedScore,triangle_extrema,_poly,_f,_U,_TINY,_outward
from ..goa_orange_integration.fast_directed_score_bounds import fast_bounds
from ..goa_orange_integration.triangular_facet_geometry import TriangleEnvelope,triangular_envelope
from ..goa_orange_integration.triangular_facet_wire import encode_triangle_wire
from ..goa_orange.cross_space import _SIMPLEX
from .joint_source_model import combined_bounds,coordinate_box,D,FACES,center_model
from fractions import Fraction as F

@dataclass(frozen=True)
class IrreducibleWitness:
    certified:bool
    pairs:tuple
    best_vertices:tuple
    worst_vertices:tuple
    center_evaluations:int
    pair_evaluations:int
    hypothetical_packet_bytes:int
    local_numeric_bytes:int
    gate:str='none'
    geometry_setup_cpu_ms:float=0.
    geometry_review_bytes:int=0
    geometry_array_bytes:int=0
    current_pairs:tuple=()
    excluded_rows:int=0
    context_bytes:int=0
    context_verify_cpu_ms:float=0.
    best_points:tuple=()
    interior_attempts:int=0
    interior_checks:int=0
    interior_proofs:int=0
    interior_improved_facets:int=0
    interior_logical_bytes:int=0
    interior_cpu_ms:float=0.
    interior_locations:tuple=()
    reused_center_rows:int=0
    recomputed_center_rows:int=0
    reuse_retained_bytes:int=0
    reuse_integrity_bytes:int=0
    reuse_retention_cpu_ms:float=0.
    execution_permitted:bool=field(default=False,init=False)

def prove_irreducible(prepared,x,theta,rad,max_ref,cells,known,available,*,engine='square',current_prefix=None,current_context=None):
    """For every candidate i, exhibit competitor j in one allowed world.

    A certified pair means i's hypothetical worst missing completion
    loses to j's hypothetical best missing completion uniformly over
    current known cells and shared model radius. It is not a statement
    about the actual missing point or the actual numerical winner.
    """
    if engine not in ('square','cross','gated','gated_reuse','gated_exclusion','gated_interior','gated_interior_reuse'):raise ValueError('explicit witness engine')
    if type(prepared)is not PreparedDirectedScore or type(cells)is not tuple:raise ValueError('explicit bounded witness geometry')
    n=len(cells);known=np.asarray(known);avail=np.asarray(available)
    if known.shape!=(n,FACES)or known.dtype!=np.bool_ or avail.shape!=(n,)or avail.dtype!=np.bool_:raise ValueError('typed witness availability')
    empty=IrreducibleWitness(False,(),(),(),0,0,0,0)
    if not 2<=n<=128 or avail.size==0 or not avail.all()or known.all():return empty
    if any(type(c)is not TriangleEnvelope or len(c.depths)!=FACES for c in cells):raise ValueError('compatible explicit witness cells')
    if any(not known[i,j]and cells[i].depths[j]!=0 for i in range(n)for j in range(FACES)):raise ValueError('missing facet cannot carry an observed prefix')
    if engine in ('gated_exclusion','gated_interior','gated_interior_reuse'):
        rr=np.asarray(rad)
        if rr.shape!=(D+1,)or np.any(rr>1e6):engine='gated_reuse'
        else:
            if type(current_context)is not tuple or len(current_context)!=3:raise ValueError('explicit current strict exclusion context')
            if engine in ('gated_interior','gated_interior_reuse'):
                from .convex_hypothetical_minimum import prove_convex_fallback
                return prove_convex_fallback(prepared,x,theta,rad,max_ref,cells,known,avail,current_prefix,*current_context,reuse=engine=='gated_interior_reuse')
            from .current_exclusion_witness import prove_current_exclusion
            return prove_current_exclusion(prepared,x,theta,rad,max_ref,cells,known,avail,current_prefix,*current_context)
    setup=time.process_time_ns()
    full=TriangleEnvelope((0,)*FACES,(0,)*FACES,engine='vectorized');verts=prepared.facet_vertices(full)
    best=[];worst=[]
    for j,v in enumerate(verts):
        a=prepared.a[2*j:2*j+2];l=prepared.l[2*j:2*j+2]
        scores=tuple(_poly(vertex,a,l)for vertex in v)
        best.append(min(range(3),key=lambda k:(scores[k],k)));worst.append(max(range(3),key=lambda k:(scores[k],-k)))
    # These are explicit hypothetical legal simplex vertices, not
    # inferred/observed source points. A depth16 cell contains each
    # vertex, so bounding the entire tiny cell is conservative.
    reuse=engine=='gated_reuse';reviewbytes=0
    if reuse:
        if type(current_prefix)is not tuple or len(current_prefix)!=2:raise ValueError('reviewed witness requires explicit current prefix')
        from .reviewed_witness_vertices import reviewed_synthetic,reviewed_fast_bounds,reviewed_coordinate_box
        batch=reviewed_synthetic(cells,known,tuple(best),tuple(worst),*current_prefix)
        wb=sum(map(len,batch.packets));reviewbytes=batch.review_bytes;arraybytes=batch.array_bytes+full.vertices.nbytes+full.offset.nbytes+full.scales.nbytes
        setupms=(time.process_time_ns()-setup)/1e6;b=reviewed_fast_bounds(prepared,batch)
        engine='gated'
    else:
        vertex_codes=tuple(triangular_envelope(np.eye(3)[k:k+1],np.array([16]),engine='vectorized').codes[0]for k in range(3))
        low=[];high=[]
        for i,c in enumerate(cells):
            d=list(c.depths);lc=list(c.codes);hc=list(c.codes)
            for j in np.flatnonzero(~known[i]):
                j=int(j);d[j]=16;lc[j]=vertex_codes[best[j]];hc[j]=vertex_codes[worst[j]]
            low.append(TriangleEnvelope(tuple(d),tuple(lc),engine='vectorized'));high.append(TriangleEnvelope(tuple(d),tuple(hc),engine='vectorized'))
        aug=tuple(high+low);wb=sum(len(encode_triangle_wire(c))for c in aug)
        arraybytes=sum(c.vertices.nbytes+c.offset.nbytes+c.scales.nbytes for c in aug+(full,))+3*(9+3+1)*8
        setupms=(time.process_time_ns()-setup)/1e6;b=fast_bounds(prepared,aug)
    basebytes=wb+2*n*(16+FACES*8)+2*FACES*8
    gate='none'
    if engine=='gated':
        xx=np.asarray(x);tt=np.asarray(theta);rr=np.asarray(rad)
        supported=(xx.shape==(D,)and tt.shape==(D*D+D,)and rr.shape==(D+1,)and
            np.isfinite(np.r_[xx,tt,rr,max_ref]).all()and np.all((rr>=0.)&(rr<=1e6))and
            max(np.max(abs(xx)),np.max(abs(tt)),float(max_ref))<=1e6 and 0<=max_ref)
        if not supported:engine='square'
    if engine=='gated':
        from .independent_witness_gate import center_gate,independent_witness_pairs
        if not center_gate(b.lower,b.upper):
            # No complete cross proof possible at this refinement.
            # No partial pair claims because none evaluated.
            return IrreducibleWitness(False,(),tuple(best),tuple(worst),2*n,0,wb,basebytes+2*n*8,'negative',setupms,reviewbytes,arraybytes)
        gate='fallback'
    lo,hi=reviewed_coordinate_box(prepared,batch)if reuse else coordinate_box(prepared,aug);boxbytes=lo.nbytes+hi.nbytes
    if gate=='fallback':
        independent=independent_witness_pairs(x,theta,rad,max_ref,b.lower,b.upper,lo,hi)
        if len(independent)==n:
            return IrreducibleWitness(True,independent,tuple(best),tuple(worst),2*n,0,wb,basebytes+boxbytes+2*n*8+3*n*8,'positive',setupms,reviewbytes,arraybytes)
    if engine=='square' or np.any(np.asarray(rad)>1e6):
        z=combined_bounds(x,theta,rad,max_ref,b.lower,b.upper,b.facet_width,lo,hi,np.ones(2*n,bool))
        allgap=np.asarray(z.shared_gap_lower);gap=allgap[:n,n:];npairs=(2*n)**2;gapbytes=allgap.nbytes
    else:
        from .cross_witness_bounds import cross_witness_gaps
        gap=cross_witness_gaps(x,theta,rad,max_ref,b.lower,b.upper,b.facet_width,lo,hi)
        npairs=n*n;gapbytes=gap.nbytes
    pairs=[]
    for i in range(n):
        choices=[j for j in range(n)if j!=i and gap[i,j]>0.]
        if choices:
            j=max(choices,key=lambda j:(gap[i,j],-j));pairs.append((i,j,float(gap[i,j])))
    # For fallback charge independent gate's local per-row contributions,
    # even though its pair decisions are discarded.
    extra=5*n*8 if gate=='fallback'else 0
    logical=basebytes+boxbytes+gapbytes+extra
    return IrreducibleWitness(len(pairs)==n,tuple(pairs),tuple(best),tuple(worst),2*n,npairs,wb,logical,gate,setupms,reviewbytes,arraybytes)

@dataclass(frozen=True)
class DirectRobustOracle:
    lower:tuple
    upper:tuple
    winner:int|None
    available:tuple
    execution_permitted:bool=field(default=False,init=False)

def direct_robust_oracle(x,t,points,mean,scale,available,source_view,target_view):
    """Independent strong oracle with true model and ONLY observed known values.

    Missing facets use exact rational convex extrema over full triangle.
    Actual observed known normalized FP64 values held fixed; missing
    normalization/cell rounding and native FP64 score pad retained.
    No witness-policy access to this oracle.
    """
    p=np.asarray(points,np.float64);avail=np.asarray(available)
    from ..goa_orange_integration.prepared_facet_metric import _validate
    if p.ndim!=3 or p.shape[1:]!=(FACES,3)or not 1<=len(p)<=256 or avail.shape!=(len(p),)or avail.dtype!=np.bool_:raise ValueError('bounded direct oracle inventory')
    known,_=_validate(p);prep=PreparedDirectedScore(center_model(t,source_view,target_view),x,mean,scale)
    full=TriangleEnvelope((0,)*FACES,(0,)*FACES,engine='vectorized');verts=prep.facet_vertices(full)
    mean=np.asarray(mean);scale=np.asarray(scale);out=[]
    for row,k in zip(p,known):
        low=high=prep.constant;pad=F(0);B=[]
        for j in range(FACES):
            aa=prep.a[2*j:2*j+2];ll=prep.l[2*j:2*j+2]
            if k[j]:
                y=(row[j]@_SIMPLEX-mean[2*j:2*j+2])/scale[2*j:2*j+2]
                y=tuple(map(_f,y));v=_poly(y,aa,ll);low+=v;high+=v;B.extend(map(abs,y))
            else:
                l,h=triangle_extrema(verts[j],aa,ll);low+=l;high+=h
                for c in range(2):
                    ix=2*j+c;sz=max(abs(v[c])for v in verts[j]);err=prep.yerr[ix]
                    pad+=abs(ll[c])*err+aa[c]*(2*sz*err+err*err);B.append(sz+err)
        mag=sum((2*abs(prep.theta[i*D+j]*prep.x[i])*B[j]for i in range(D)for j in range(D)),F(0))+sum((a*b*b for a,b in zip(prep.a,B)),F(0))
        count=32+8*D*D;gamma=count*_U/(1-count*_U);pad+=gamma*max(F(1),mag)+_TINY
        out.append((_outward((low-pad)/D,-1),_outward((high+pad)/D,1)))
    lo,hi=zip(*out);winner=None
    if avail.all():
        i=int(np.argmin(hi))
        if all(i==j or hi[i]<lo[j]for j in range(len(lo))):winner=i
    return DirectRobustOracle(tuple(lo),tuple(hi),winner,tuple(map(bool,avail)))

def validate_constructive_pairs(p,known,x,t,mean,scale,best,worst,pairs,source_view,target_view,*,best_points=None):
    """Audit chosen possible completions with observed known values only.

    Actual hidden missing points must be NaN here. They are never used
    to construct or validate the witness. True frozen model is oracle.
    """
    p=np.asarray(p,np.float64);known=np.asarray(known)
    if p.ndim!=3 or p.shape[1:]!=(FACES,3)or known.shape!=p.shape[:2]or np.any(np.isfinite(p[~known]))or not np.isfinite(p[known]).all():raise ValueError('oracle must exclude actual missing values')
    bestp=p.copy();worstp=p.copy()
    if best_points:
        if type(best_points)is not tuple or len(best_points)!=FACES or any(type(v)is not tuple or len(v)!=3 for v in best_points):raise ValueError('explicit legal hypothetical points required')
        bp=np.asarray(best_points,np.float64)
        if bp.shape!=(FACES,3)or not np.isfinite(bp).all()or (bp<0.).any()or (bp>1.).any()or not np.all(abs(bp.sum(axis=1)-1.)<=1e-12):raise ValueError('hypothetical point outside simplex')

    for i,j in zip(*np.where(~known)):
        bestp[i,j]=bp[j]if best_points else np.eye(3)[best[j]];worstp[i,j]=np.eye(3)[worst[j]]
    qb=((bestp@_SIMPLEX).reshape(len(p),D)-mean)/scale;qw=((worstp@_SIMPLEX).reshape(len(p),D)-mean)/scale
    model=center_model(t,source_view,target_view);b=model.score(np.asarray(x)[None,:],qb,source_view=source_view,target_view=target_view)[0];w=model.score(np.asarray(x)[None,:],qw,source_view=source_view,target_view=target_view)[0]
    gaps=tuple(float(w[i]-b[j])for i,j,_ in pairs)
    if not all(g>0. for g in gaps):raise AssertionError('constructive missing ambiguity witness fails actual known/full-model oracle')
    return gaps
