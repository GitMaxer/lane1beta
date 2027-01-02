"""R36 exact convex group score on one declared latent simplex."""
from __future__ import annotations
from dataclasses import dataclass,field
from fractions import Fraction as F
from ..goa_orange_integration.directed_score_bounds import _poly,PreparedDirectedScore
from ..goa_orange_integration.triangular_facet_geometry import TriangleEnvelope
from .joint_source_model import FACES

_CORNERS=((F(1),F(0),F(0)),(F(0),F(1),F(0)),(F(0),F(0),F(1)))
def mapped_barycentric(q,perm):return tuple(q[j]for j in perm)

def group_vertex_geometry(prepared,facets,perms):
    if type(prepared)is not PreparedDirectedScore or len(facets)!=len(perms)or not facets or any(type(i)is not int or not 0<=i<FACES for i in facets)or any(type(p)is not tuple or len(p)!=3 or set(p)!={0,1,2}for p in perms):raise ValueError('explicit latent facet geometry')
    full=TriangleEnvelope((0,)*FACES,(0,)*FACES,engine='vectorized');verts=prepared.facet_vertices(full)
    # Each member's normalized triangle indexed by latent q corner.
    return tuple(tuple(verts[f][p.index(i)]for i in range(3))for f,p in zip(facets,perms,strict=True))

def group_score(q,prepared,facets,vertices):
    if len(q)!=3 or sum(q)!=1 or any(x<0 for x in q):raise ValueError('legal latent simplex')
    z=F(0)
    for f,v in zip(facets,vertices,strict=True):
        y=tuple(sum((q[i]*v[i][j]for i in range(3)),F(0))for j in range(2))
        z+=_poly(y,prepared.a[2*f:2*f+2],prepared.l[2*f:2*f+2])
    return z

@dataclass(frozen=True)
class GroupExtrema:
    minimum:F
    maximum:F
    best:tuple
    worst:tuple
    best_location:str
    execution_permitted:bool=field(default=False,init=False)

def group_extrema(prepared,facets,perms):
    """Direct analytic coefficient sum; exact PSD 2D latent quadratic."""
    vertices=group_vertex_geometry(prepared,facets,perms);A=B=C=R=S=K=F(0)
    for f,z in zip(facets,vertices,strict=True):
        a=prepared.a[2*f:2*f+2];l=prepared.l[2*f:2*f+2];v0,v1,v2=z
        if any(q<0 for q in a):raise ValueError('convex group penalty')
        u=tuple(v1[j]-v0[j]for j in range(2));v=tuple(v2[j]-v0[j]for j in range(2))
        A+=sum((a[j]*u[j]*u[j]for j in range(2)),F(0));B+=sum((a[j]*v[j]*v[j]for j in range(2)),F(0));C+=sum((a[j]*u[j]*v[j]for j in range(2)),F(0))
        R+=sum(((2*a[j]*v0[j]+l[j])*u[j]for j in range(2)),F(0));S+=sum(((2*a[j]*v0[j]+l[j])*v[j]for j in range(2)),F(0));K+=_poly(v0,a,l)
    det=A*B-C*C
    if A<0 or B<0 or det<0:raise ValueError('nonconvex latent quadratic')
    def score(q):
        _,r,s=q
        return K+A*r*r+B*s*s+2*C*r*s+R*r+S*s
    vals=tuple(score(q)for q in _CORNERS);worst=max(range(3),key=lambda j:(vals[j],-j));cand=[(vals[j],0,_CORNERS[j],'corner')for j in range(3)]
    for i in range(3):
        q0,q1=_CORNERS[i],_CORNERS[(i+1)%3];r,s=q0[1:];dr=q1[1]-r;ds=q1[2]-s
        a=A*dr*dr+B*ds*ds+2*C*dr*ds;b=(2*A*r+2*C*s+R)*dr+(2*B*s+2*C*r+S)*ds
        if a>0:
            t=max(F(0),min(F(1),-b/(2*a)))
            if 0<t<1:
                q=tuple((1-t)*x+t*y for x,y in zip(q0,q1));cand.append((score(q),1,q,'edge'))
    if det>0:
        r=(C*S-B*R)/(2*det);s=(C*R-A*S)/(2*det);q=(1-r-s,r,s)
        if all(z>=0 for z in q):cand.append((score(q),2,q,'interior'if all(z>0 for z in q)else'edge'))
    low,_,best,loc=min(cand,key=lambda q:(q[0],q[1],q[2]));high=vals[worst]
    if sum(best)!=1 or any(z<0 for z in best)or low!=group_score(best,prepared,facets,vertices)or high!=group_score(_CORNERS[worst],prepared,facets,vertices):raise AssertionError('latent exact extremum mismatch')
    return GroupExtrema(low,high,best,_CORNERS[worst],loc)

def independent_group_extrema(prepared,facets,perms):
    """Independent exact oracle: derive Hessian from six evaluations.

    No direct coefficient-summing or use of group_extrema result.
    """
    vertices=group_vertex_geometry(prepared,facets,perms)
    def score(q):return group_score(q,prepared,facets,vertices)
    v=tuple(score(q)for q in _CORNERS);lo=min(v);hi=max(v)
    mids=[]
    for i in range(3):
        q0,q1=_CORNERS[i],_CORNERS[(i+1)%3];qm=tuple((x+y)/2 for x,y in zip(q0,q1));fm=score(qm);mids.append(fm)
        a=2*(v[i]+v[(i+1)%3]-2*fm);b=v[(i+1)%3]-v[i]-a
        if a<0:raise ValueError('nonconvex exact evaluation')
        if a>0:
            t=max(F(0),min(F(1),-b/(2*a)));q=tuple((1-t)*x+t*y for x,y in zip(q0,q1));lo=min(lo,score(q))
    K=v[0];A=2*(v[1]+K-2*mids[0]);B=2*(v[2]+K-2*mids[2]);R=v[1]-K-A;S=v[2]-K-B
    C=2*(mids[1]-K-A/4-B/4-R/2-S/2);det=A*B-C*C
    if A<0 or B<0 or det<0:raise ValueError('nonconvex independently reconstructed latent quadratic')
    if det>0:
        r=(C*S-B*R)/(2*det);s=(C*R-A*S)/(2*det);q=(1-r-s,r,s)
        if all(z>=0 for z in q):lo=min(lo,score(q))
    return lo,hi
