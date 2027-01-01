"""Bounded phase-manifold projection for an observed/numerical candidate C.

Inspired by toroidal structure of SSPs, not an implementation of learned
geodesic flow matching. No source authorization or universal uniqueness.
An optimizer can produce a mathematically nearby but false point.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from .geometry import Geometry,immutable
from .weighted_spectrum import WeightedGeometry

@dataclass(frozen=True)
class Projection:
    coordinates:np.ndarray
    code:np.ndarray
    residual:float
    starts:int
    converged:int
    authority:bool=False
    execution_permitted:bool=False

class ManifoldCleanup:
    def __init__(self,chart):
        if type(chart)is Geometry:
            g=chart;a=np.full(len(g.omega),g.amplitude)
        elif type(chart)is WeightedGeometry:
            g=chart.base;a=np.sqrt(chart.weights)
        else:raise ValueError("actual bounded geometry")
        self.chart=chart;self.geometry=g;self.a=immutable(a);self.omega=g.omega
        self.bounds=tuple((q.low,q.high)for q in g.axes)
        self.anchors=[]
        for j,q in enumerate(g.axes):
            f=2*np.pi/q.span if q.cyclic else np.pi/q.span
            ix=np.flatnonzero((np.count_nonzero(g.omega,axis=1)==1)&np.isclose(abs(g.omega[:,j]),f,atol=1e-12,rtol=0))
            if not len(ix):raise ValueError("fundamental pure axis anchors required")
            self.anchors.append(tuple(map(int,ix)))
        self.anchors=tuple(self.anchors)
    def _value(self,c):
        q=np.asarray(c,dtype=float)
        if q.shape!=(self.geometry.dimensions,)or not np.isfinite(q).all():raise ValueError("finite matching C")
        return q[::2]+1j*q[1::2]
    def torus(self,c):
        z=self._value(c);m=abs(z)
        v=np.where(m>0,z/np.maximum(m,1e-300),1+0j)*self.a
        return np.stack((v.real,v.imag),axis=-1).ravel()
    def anchor(self,c):
        z=self._value(c);out=[]
        for j,ix in enumerate(self.anchors):
            q=self.geometry.axes[j];ix=np.asarray(ix)
            # Each eligible anchor has the same absolute fundamental freq;
            # conjugation aligns sign. Sum carries observed magnitude.
            v=z[ix]*np.sign(self.omega[ix,j]).clip(min=0)+np.conj(z[ix])*(-np.sign(self.omega[ix,j])).clip(min=0)
            theta=np.angle(v.sum());f=abs(self.omega[ix[0],j]);step=2*np.pi/f
            center=(q.low+q.high)/2
            val=theta/f+step*round((center-theta/f)/step)
            if q.cyclic:val=(val-q.low)%q.span+q.low
            else:val=float(np.clip(val,q.low,q.high))
            out.append(val)
        return np.asarray(out)
    def project(self,c,*,starts=3,initial=None,maxiter=96):
        z=self._value(c)
        if type(starts)is not int or starts not in (1,3,5)or type(maxiter)is not int or not 1<=maxiter<=256:raise ValueError("bounded projection work")
        w=self.omega;a=self.a
        def objective(x):
            p=w@x;co=np.cos(p);si=np.sin(p)
            ar=a*co-z.real;ai=a*si-z.imag
            loss=float(ar@ar+ai@ai)
            grad=2*w.T@(a*(-ar*si+ai*co))
            return loss,grad
        x0=self.anchor(c);center=np.array([(lo+hi)/2 for lo,hi in self.bounds])
        guesses=[x0]
        if starts>=3:
            guesses.extend([center, center.copy()])
            for j,q in enumerate(self.geometry.axes):
                if q.cyclic:
                    guesses[1][j]=x0[j]+q.span/3;guesses[2][j]=x0[j]-q.span/3
        if starts==5:
            guesses.extend([x0.copy(),x0.copy()])
            for j,q in enumerate(self.geometry.axes):
                if q.cyclic:
                    guesses[3][j]+=q.span/2;guesses[4][j]-=q.span/2
                else:guesses[3][j]=(x0[j]+q.low)/2;guesses[4][j]=(x0[j]+q.high)/2
        if initial is not None:guesses.append(self.geometry.coordinates(initial))
        best=None;ok=0
        for start in guesses:
            bounds=[(start[k]-q.span,start[k]+q.span)if q.cyclic else self.bounds[k]for k,q in enumerate(self.geometry.axes)]
            r=minimize(objective,start,jac=True,method="L-BFGS-B",bounds=bounds,options={"maxiter":maxiter,"ftol":1e-13,"gtol":1e-9})
            if r.success:ok+=1
            if np.isfinite(r.fun)and(np.isfinite(r.x).all())and(best is None or r.fun<best[0]):best=(float(r.fun),r.x)
        if best is None:raise ValueError("no finite geometric candidate")
        x=self.geometry.coordinates(best[1]);code=self.chart.encode(x);res=float(np.linalg.norm(code-np.asarray(c))/np.linalg.norm(self.a))
        return Projection(immutable(x),immutable(code),res,len(guesses),ok)
