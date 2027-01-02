"""Exact ideal separable directed quadratic on local simplex triangles."""
from dataclasses import dataclass,field
from fractions import Fraction as F
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .contrastive_orientation import ContrastiveOrientation
from .triangular_facet_geometry import TriangleEnvelope

def _f(x):return F.from_float(float(x))
_U=F(1,1<<52)
# Triadic cells are selected from an admitted simplex with 1e-10 sum tolerance.
# This includes normalized point and dyadic subdivision boundary slack.
_CELL_EPS=F(4,10**10)
_TINY=F(1,10**280)

@dataclass(frozen=True)
class DirectedScoreBounds:
    lower:float
    upper:float
    box_lower:float
    box_upper:float
    per_facet:tuple
    logical_bits:int
    execution_permitted:bool=field(default=False,init=False)

def _poly(v,a,l):
    return sum((a[j]*v[j]*v[j]+l[j]*v[j]for j in range(2)),F(0))
def _cross(a,b):return a[0]*b[1]-a[1]*b[0]
def _inside(p,verts):
    v0,v1,v2=verts;u=tuple(v1[j]-v0[j]for j in range(2));v=tuple(v2[j]-v0[j]for j in range(2));w=tuple(p[j]-v0[j]for j in range(2))
    denom=_cross(u,v)
    if denom==0:return False
    r=_cross(w,v)/denom;s=_cross(u,w)/denom
    return r>=0 and s>=0 and r+s<=1

def triangle_extrema(vertices,a,l):
    if any(v<0 for v in a):raise ValueError('convex target penalty required')
    scores=[_poly(v,a,l)for v in vertices];lo=min(scores);hi=max(scores)
    for k in range(3):
        v,w=vertices[k],vertices[(k+1)%3];d=tuple(w[j]-v[j]for j in range(2))
        A=sum((a[j]*d[j]*d[j]for j in range(2)),F(0))
        B=sum(((2*a[j]*v[j]+l[j])*d[j]for j in range(2)),F(0))
        if A>0:
            t=max(F(0),min(F(1),-B/(2*A)));lo=min(lo,_poly(tuple(v[j]+t*d[j]for j in range(2)),a,l))
    if all(v>0 for v in a):
        stationary=tuple(-l[j]/(2*a[j])for j in range(2))
        if _inside(stationary,vertices):lo=min(lo,_poly(stationary,a,l))
    return lo,hi

def box_extrema(vertices,a,l):
    lo=F(0);hi=F(0)
    for j in range(2):
        x=min(v[j]for v in vertices);y=max(v[j]for v in vertices)
        def f(t):return a[j]*t*t+l[j]*t
        ends=(f(x),f(y));hi+=max(ends)
        if a[j]>0:z=max(x,min(y,-l[j]/(2*a[j])));lo+=f(z)
        else:lo+=min(ends)
    return lo,hi

def _outward(x,direction):
    f=float(x)
    return float(np.nextafter(f, -np.inf if direction<0 else np.inf))

class PreparedDirectedScore:
    """Detached exact polynomial coefficients for one normalized source query."""
    def __init__(self,model,query,target_mean,target_scale):
        if type(model)is not ContrastiveOrientation or model.mode not in ('raw_diagonal','cross_diagonal','cross_full'):
            raise ValueError('bounded real directed model')
        D=model.dimension
        if not 2<=D<=128 or D%2 or model.mode=='cross_full' and D>32:raise ValueError('bounded product simplex dimension')
        x=np.asarray(query,dtype=np.float64);m=np.asarray(target_mean,dtype=np.float64);s=np.asarray(target_scale,dtype=np.float64)
        theta=np.asarray(model.coefficients,dtype=np.float64)
        if x.shape!=(D,)or m.shape!=(D,)or s.shape!=(D,)or any(not np.isfinite(v).all()for v in (x,m,s,theta))or np.max(abs(x))>1e10 or np.max(abs(m))>1e6 or np.min(s)<1e-12 or np.max(s)>1e8 or np.max(abs(theta))>1e6:
            raise ValueError('bounded finite directed score operands')
        self.D=D;self.x=tuple(map(_f,x));self.mean=tuple(map(_f,m));self.scale=tuple(map(_f,s));self.theta=tuple(map(_f,theta));self.mode=model.mode
        if model.mode=='raw_diagonal':
            if len(theta)!=D or (theta<0).any():raise ValueError('positive target metric')
            self.a=self.theta;self.l=tuple(-2*a*z for a,z in zip(self.a,self.x));self.constant=sum((a*z*z for a,z in zip(self.a,self.x)),F(0))
        elif model.mode=='cross_diagonal':
            if len(theta)!=2*D or (theta[D:]<0).any():raise ValueError('nonnegative target penalty')
            self.a=self.theta[D:];self.l=tuple(-2*self.theta[j]*self.x[j]for j in range(D));self.constant=F(0)
        else:
            if len(theta)!=D*D+D or (theta[D*D:]<0).any():raise ValueError('nonnegative target penalty')
            self.a=self.theta[D*D:];self.l=tuple(-2*sum((self.x[i]*self.theta[i*D+j]for i in range(D)),F(0))for j in range(D));self.constant=F(0)
        self.simplex=tuple(tuple(map(_f,row))for row in _SIMPLEX)
        self.slack=tuple((_CELL_EPS+64*_U)*sum((abs(row[j%2])for row in self.simplex),F(0))for j in range(D))
        self.raw_bound=tuple(max(abs(row[j%2])for row in self.simplex)+self.slack[j]for j in range(D))
        self.yerr=tuple((self.slack[j]+16*_U*(self.raw_bound[j]+abs(self.mean[j])))/self.scale[j] for j in range(D))

    def facet_vertices(self,envelope):
        if type(envelope)is not TriangleEnvelope or len(envelope.depths)*2!=self.D:raise ValueError('compatible explicit triangle inventory')
        v=[]
        for i,verts in enumerate(envelope.vertices):
            v.append(tuple(tuple((sum((_f(b)*self.simplex[k][j]for k,b in enumerate(vertex)),F(0))-self.mean[2*i+j])/self.scale[2*i+j]for j in range(2))for vertex in verts))
        return tuple(v)

    def bounds(self,envelope):
        verts=self.facet_vertices(envelope);exact=[];blo=[];bhi=[];sizes=[]
        for i,v in enumerate(verts):
            a=self.a[2*i:2*i+2];l=self.l[2*i:2*i+2]
            lo,hi=triangle_extrema(v,a,l);xlo,xhi=box_extrema(v,a,l);exact.append((lo,hi));blo.append(xlo);bhi.append(xhi)
            sizes.extend(max(abs(z[j])for z in v)for j in range(2))
        # Perturbation margin from admitted simplex/cell packing/normalization to actual
        # normalized float score inputs. Ideal coefficients are exact binary64 operands.
        localpad=tuple(abs(self.l[j])*self.yerr[j]+self.a[j]*(2*sizes[j]*self.yerr[j]+self.yerr[j]**2)for j in range(self.D))
        B=tuple(sizes[j]+self.yerr[j]for j in range(self.D))
        if self.mode=='raw_diagonal':scale=sum((a*(abs(x)+b)**2 for a,x,b in zip(self.a,self.x,B)),F(0))
        elif self.mode=='cross_diagonal':scale=sum((2*abs(self.theta[j]*self.x[j])*B[j]+self.a[j]*B[j]**2 for j in range(self.D)),F(0))
        else:scale=sum((2*abs(self.theta[i*self.D+j]*self.x[i])*B[j]for i in range(self.D)for j in range(self.D)),F(0))+sum((a*b*b for a,b in zip(self.a,B)),F(0))
        # Conservative standard finite binary64 operation count (more than actual
        # feature/BLAS path). Add tiny absolute margin for subnormal operations.
        count=32+8*self.D*self.D;gamma=count*_U/(1-count*_U)
        rnd=gamma*max(F(1),scale)+_TINY
        pad=sum(localpad,F(0))+rnd;D=F(self.D)
        low=(self.constant+sum((x[0]for x in exact),F(0))-pad)/D
        high=(self.constant+sum((x[1]for x in exact),F(0))+pad)/D
        xlo=(self.constant+sum(blo,F(0))-pad)/D;xhi=(self.constant+sum(bhi,F(0))+pad)/D
        intervals=tuple((_outward((a-localpad[2*i]-localpad[2*i+1])/D,-1),_outward((b+localpad[2*i]+localpad[2*i+1])/D,1))for i,(a,b)in enumerate(exact))
        return DirectedScoreBounds(_outward(low,-1),_outward(high,1),_outward(xlo,-1),_outward(xhi,1),intervals,envelope.logical_bits)
