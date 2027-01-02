"""R34 exact rational legal hypothetical argmin; no missing-point inference."""
from __future__ import annotations
from dataclasses import dataclass,field,replace
from fractions import Fraction as F
import time
import numpy as np
from ..goa_orange_integration.directed_score_bounds import PreparedDirectedScore,_poly,_cross,triangle_extrema
from ..goa_orange_integration.triangular_facet_geometry import TriangleEnvelope
from .joint_source_model import FACES
from .current_exclusion_witness import prove_current_exclusion

@dataclass(frozen=True)
class FacetArgmin:
    barycentric:tuple
    score:F
    best_corner:int
    corner_score:F
    location:str
    execution_permitted:bool=field(default=False,init=False)

def facet_argmin(vertices,a,l):
    """Exact convex separable quadratic minimizer on a triangle.

    Enumerate vertices, exact clipped stationary points of edges, feasible
    interior stationary (positive both diagonal quadratic entries). In a
    semidefinite flat direction, a boundary minimum always exists.
    """
    if type(vertices)is not tuple or len(vertices)!=3 or any(len(v)!=2 for v in vertices)or len(a)!=2 or len(l)!=2 or any(x<0 for x in a):raise ValueError('convex exact facet required')
    verts=tuple(tuple(F(z)for z in v)for v in vertices);a=tuple(map(F,a));l=tuple(map(F,l));corners=tuple(tuple(F(i==j)for j in range(3))for i in range(3))
    scores=tuple(_poly(v,a,l)for v in verts);best=min(range(3),key=lambda j:(scores[j],j));cand=[(scores[best],0,corners[best],'corner')]
    for k in range(3):
        q=(k+1)%3;v,w=verts[k],verts[q];d=tuple(w[j]-v[j]for j in range(2));A=sum((a[j]*d[j]*d[j]for j in range(2)),F(0));B=sum(((2*a[j]*v[j]+l[j])*d[j]for j in range(2)),F(0))
        if A>0:
            t=max(F(0),min(F(1),-B/(2*A)))
            if 0<t<1:
                b=[F(0)]*3;b[k]=1-t;b[q]=t;point=tuple(v[j]+t*d[j]for j in range(2))
                cand.append((_poly(point,a,l),1,tuple(b),'edge'))
    if all(z>0 for z in a):
        z=tuple(-l[j]/(2*a[j])for j in range(2));v0,v1,v2=verts;u=tuple(v1[j]-v0[j]for j in range(2));v=tuple(v2[j]-v0[j]for j in range(2));w=tuple(z[j]-v0[j]for j in range(2));den=_cross(u,v)
        if den!=0:
            r=_cross(w,v)/den;s=_cross(u,w)/den;b=(1-r-s,r,s)
            if all(j>=0 for j in b):cand.append((_poly(z,a,l),2,b,'interior'if all(j>0 for j in b)else'edge'))
    score,_,b,where=min(cand,key=lambda q:(q[0],q[1],q[2]))
    if sum(b)!=1 or any(z<0 for z in b):raise AssertionError('illegal exact hypothetical minimizer')
    # Independently existing exact extrema oracle, not the actual missing point.
    if score!=triangle_extrema(verts,a,l)[0]:raise AssertionError('exact argmin differs from convex extrema oracle')
    return FacetArgmin(b,score,best,scores[best],where)

def float_barycentric(b):
    if type(b)is not tuple or len(b)!=3 or sum(b)!=1 or any(x<0 for x in b):raise ValueError('exact legal barycentric point')
    z=list(map(float,b));j=max(range(3),key=lambda i:(b[i],-i));z[j]=1.-sum(z[i]for i in range(3)if i!=j)
    if not all(np.isfinite(z))or any(v<0. or v>1. for v in z)or abs(sum(z)-1.)>1e-15:raise ValueError('unsupported hypothetical FP64 conversion')
    return tuple(z)

def minimum_points(prepared,known):
    if type(prepared)is not PreparedDirectedScore:raise ValueError('exact prepared facet coefficients')
    k=np.asarray(known)
    if k.ndim!=2 or k.shape[1]!=FACES or k.dtype!=np.bool_:raise ValueError('explicit known mask')
    full=TriangleEnvelope((0,)*FACES,(0,)*FACES,engine='vectorized');verts=prepared.facet_vertices(full)
    pts=[];improved=0;logical=0;locations=[]
    for j,v in enumerate(verts):
        a=prepared.a[2*j:2*j+2];l=prepared.l[2*j:2*j+2]
        scores=tuple(_poly(z,a,l)for z in v);best=min(range(3),key=lambda q:(scores[q],q))
        if k[:,j].all():pts.append(tuple(float(i==best)for i in range(3)));locations.append('known');continue
        r=facet_argmin(v,a,l)
        if r.score<r.corner_score:
            improved+=1;pts.append(float_barycentric(r.barycentric));locations.append(r.location)
        else:pts.append(tuple(float(i==best)for i in range(3)));locations.append('corner')
        logical+=sum((abs(q.numerator).bit_length()+q.denominator.bit_length()+7)//8 for q in r.barycentric+(r.score,r.corner_score))
    logical+=FACES*3*8
    return tuple(pts),improved,logical,tuple(locations)

def prove_convex_fallback(prepared,x,theta,rad,max_ref,cells,known,available,current_prefix,context,source,target,*,reuse=False):
    # Incumbent exact R33 always first; no re-evaluation after a proof.
    if reuse:
        base,retained=prove_current_exclusion(prepared,x,theta,rad,max_ref,cells,known,available,current_prefix,context,source,target,retain_geometry=True)
    else:
        base=prove_current_exclusion(prepared,x,theta,rad,max_ref,cells,known,available,current_prefix,context,source,target)
        retained=None
    if base.certified:return base
    start=time.process_time_ns();pts,improved,logical,locations=minimum_points(prepared,known)
    if not improved:return replace(base,local_numeric_bytes=base.local_numeric_bytes+logical,interior_attempts=1,interior_logical_bytes=logical,interior_cpu_ms=(time.process_time_ns()-start)/1e6)
    if reuse:
        from .reuse_convex_witness import prove_reused_fallback
        alt=prove_reused_fallback(prepared,x,theta,rad,max_ref,cells,known,available,current_prefix,context,source,target,retained,pts)
    else:alt=prove_current_exclusion(prepared,x,theta,rad,max_ref,cells,known,available,current_prefix,context,source,target,best_points=pts)
    keep=alt if alt.certified else base
    return replace(keep,center_evaluations=base.center_evaluations+alt.center_evaluations,pair_evaluations=base.pair_evaluations+alt.pair_evaluations,
        hypothetical_packet_bytes=base.hypothetical_packet_bytes+alt.hypothetical_packet_bytes,local_numeric_bytes=base.local_numeric_bytes+alt.local_numeric_bytes+logical,
        geometry_setup_cpu_ms=base.geometry_setup_cpu_ms+alt.geometry_setup_cpu_ms,geometry_review_bytes=base.geometry_review_bytes+alt.geometry_review_bytes,
        geometry_array_bytes=base.geometry_array_bytes+alt.geometry_array_bytes,excluded_rows=base.excluded_rows+alt.excluded_rows,
        context_bytes=base.context_bytes+alt.context_bytes-context.context_bytes,context_verify_cpu_ms=base.context_verify_cpu_ms+alt.context_verify_cpu_ms,
        interior_attempts=1,interior_checks=1,interior_proofs=int(alt.certified),interior_improved_facets=improved,interior_logical_bytes=logical,
        interior_cpu_ms=(time.process_time_ns()-start)/1e6,interior_locations=locations if alt.certified else(),
        reused_center_rows=alt.reused_center_rows,recomputed_center_rows=alt.recomputed_center_rows,reuse_retained_bytes=base.reuse_retained_bytes,
        reuse_integrity_bytes=base.reuse_integrity_bytes+alt.reuse_integrity_bytes,reuse_retention_cpu_ms=base.reuse_retention_cpu_ms)
