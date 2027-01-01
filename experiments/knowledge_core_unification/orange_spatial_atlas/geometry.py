"""A01: bounded, continuous paired-real atlas with explicit topology.

C is a numerical coordinate, not an opaque source identity. Raw positions
are supplied by an observation layer; rotations imply candidate positions,
not observed events. Neither ZAP nor a readout is imported.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np


@dataclass(frozen=True)
class Axis:
    name: str
    low: float
    high: float
    cyclic: bool = False

    def __post_init__(self):
        if type(self.name) is not str or not self.name or type(self.cyclic) is not bool:
            raise ValueError("typed axis")
        if not np.isfinite([self.low,self.high]).all() or self.high <= self.low:
            raise ValueError("finite chart bounds")

    @property
    def span(self):
        return self.high-self.low


def immutable(a):
    a=np.ascontiguousarray(a,dtype="<f8")
    return np.frombuffer(a.tobytes(),dtype="<f8").reshape(a.shape)


@dataclass(frozen=True,init=False,eq=False)
class Geometry:
    """Immutable spectrum. The 64D prefix is four bytes/dim if persisted FP32.

    Equal plane amplitude 1/sqrt(base_planes); wider bands never silently
    renormalize old coordinates. similarity() normalizes by selected plane
    count, independent of stored amplitude.
    """
    axes: tuple[Axis,...]
    omega: np.ndarray
    base_planes: int
    id: str

    def __init__(self,axes,omega,*,base_planes=32):
        axes=tuple(axes);w=np.asarray(omega,dtype=np.float64)
        if not axes or any(type(a) is not Axis for a in axes) or len({a.name for a in axes})!=len(axes):
            raise ValueError("distinct axes")
        if w.ndim!=2 or w.shape[1]!=len(axes) or not np.isfinite(w).all() or not len(w):
            raise ValueError("finite [plane,axis] spectral matrix")
        if type(base_planes) is not int or not 1<=base_planes<=len(w):
            raise ValueError("valid base band")
        for j,a in enumerate(axes):
            if a.cyclic:
                h=w[:,j]*a.span/(2*np.pi)
                if np.any(abs(h-np.rint(h))>1e-10):
                    raise ValueError("periodic axis requires integer harmonic")
        object.__setattr__(self,"axes",axes);object.__setattr__(self,"omega",immutable(w));object.__setattr__(self,"base_planes",base_planes)
        object.__setattr__(self,"id",sha256(json.dumps([(a.name,a.low,a.high,a.cyclic) for a in axes],separators=(",",":")).encode()
                       +self.omega.tobytes()+str(base_planes).encode()).hexdigest())

    @property
    def dimensions(self):return 2*len(self.omega)
    @property
    def amplitude(self):return 1/np.sqrt(self.base_planes)

    def coordinates(self,x):
        a=np.asarray(x,dtype=float)
        if a.ndim<1 or a.shape[-1]!=len(self.axes) or not np.isfinite(a).all():
            raise ValueError("finite chart coordinate")
        y=a.copy()
        for j,b in enumerate(self.axes):
            if b.cyclic:y[...,j]=(y[...,j]-b.low)%b.span+b.low
            elif np.any((y[...,j]<b.low)|(y[...,j]>b.high)):
                raise ValueError("nonperiodic point outside chart")
        return y

    def encode(self,x):
        a=self.coordinates(x)
        # Evaluate fixed-size bands separately: extension cannot select a
        # different GEMM accumulation for old coordinates.
        chunks=[]
        for start in range(0,len(self.omega),self.base_planes):
            p=a@self.omega[start:start+self.base_planes].T
            chunks.append((np.stack((np.cos(p),np.sin(p)),axis=-1)*self.amplitude).reshape(p.shape[:-1]+(2*p.shape[-1],)))
        return np.concatenate(chunks,axis=-1)

    def support(self,delta):
        d=np.asarray(delta,dtype=float)
        if d.shape!=(len(self.axes),) or not np.isfinite(d).all():
            raise ValueError("single finite displacement")
        return np.any((self.omega!=0)&(d!=0)[None,:],axis=1)

    def rotate(self,c,delta):
        """Numerical transport; never a source qualification or bound check."""
        v=np.asarray(c);d=np.asarray(delta,dtype=float)
        if v.ndim<1 or v.shape[-1]!=self.dimensions or v.dtype not in (np.float32,np.float64) or not np.isfinite(v).all():
            raise ValueError("finite matching geometry")
        mask=self.support(d);out=v.copy().reshape(v.shape[:-1]+(-1,2))
        if mask.any():
            p=self.omega[mask]@d;c,t=np.cos(p),np.sin(p)
            a,b=out[...,mask,0].copy(),out[...,mask,1].copy()
            out[...,mask,0]=a*c-b*t;out[...,mask,1]=a*t+b*c
        if not np.isfinite(out).all():raise ValueError("nonfinite transport")
        return out.reshape(v.shape)

    def move(self,x,delta):
        a=self.coordinates(x);d=np.asarray(delta,dtype=float);self.support(d)
        target=self.coordinates(a+d)
        return target,self.rotate(self.encode(a),d)

    def similarity(self,x,y,*,planes=None):
        a,b=np.asarray(x),np.asarray(y)
        n=len(self.omega) if planes is None else planes
        if type(n) is not int or not 1<=n<=len(self.omega) or a.shape[-1]!=self.dimensions or b.shape[-1]!=self.dimensions or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("matching finite coordinates and band")
        return np.sum(a[...,:2*n]*b[...,:2*n],axis=-1)*self.base_planes/n

    def local_metric(self,*,planes=None):
        n=len(self.omega) if planes is None else planes
        if type(n) is not int or not 1<=n<=len(self.omega):raise ValueError("band")
        w=self.omega[:n];return w.T@w/n

    def lower_chord(self,x,y):
        """Conservative point-distance bound from pure low-frequency anchors.

        Cyclic axes use geodesic distance; a pure fundamental row is required.
        This says nothing about opaque identity, superpositions, or points
        outside declared chart bounds. Zero indicates no certified separation.
        """
        a,b=self.coordinates(x),self.coordinates(y);d=abs(a-b)
        result=np.zeros_like(d)
        for j,axis in enumerate(self.axes):
            pure=(self.omega[:,j]!=0)&(np.count_nonzero(self.omega,axis=1)==1)
            w=abs(self.omega[pure,j])
            if axis.cyclic:
                d[...,j]=np.minimum(d[...,j],axis.span-d[...,j])
                w=w[np.isclose(w,2*np.pi/axis.span,rtol=0,atol=1e-12)]
            else:w=w[w*axis.span<=np.pi+1e-12]
            if len(w):result[...,j]=2/np.pi*self.amplitude*w.max()*d[...,j]
        return np.linalg.norm(result,axis=-1)


AXES=(Axis("x",-1.,1.),Axis("y",-1.,1.),Axis("time",-1.,1.),Axis("intensity",0.,1.),Axis("orientation",-np.pi,np.pi,True))
GROUPS=((0,1),(2,),(3,4))


def make_geometry(seed,layout="local",*,dimension=64):
    """Deterministic nested spectra, budget by number of real coordinates.

    24/24/16 = local 12/12/8 planes. 20/20/16 + 8D bridges
    = 10/10/8 + 4 planes. Dense has the same 5 pure anchors, then
    fully mixed frequency rows. Prefix is independent of requested width.
    """
    if dimension not in (64,256,512) or layout not in ("local","alternate","bridge","dense"):
        raise ValueError("registered budget/layout")
    rng=np.random.default_rng(seed)
    rows=[]
    for band in range(dimension//64):
        if layout=="local":alloc=(12,12,8,0)
        elif layout=="alternate":alloc=(16,8,8,0)
        elif layout=="bridge":alloc=(10,10,8,4)
        else:alloc=(0,0,0,32)
        if layout=="dense":
            for j,a in enumerate(AXES):
                r=np.zeros(5);r[j]=2*np.pi/a.span if a.cyclic else np.pi/a.span
                rows.append(r)
            slots=[tuple(range(5))]*27
        else:
            slots=[]
            for g,n in zip(GROUPS,alloc[:3]):
                for j in g:
                    a=AXES[j];r=np.zeros(5);r[j]=2*np.pi/a.span if a.cyclic else np.pi/a.span
                    rows.append(r)
                slots.extend([g]*(n-len(g)))
            slots.extend([(0,2),(1,3),(2,4),(0,4)] if alloc[3] else [])
        for slot in slots:
            r=np.zeros(5)
            for j in slot:
                a=AXES[j]
                r[j]=rng.integers(-3,4)*2*np.pi/a.span if a.cyclic else rng.normal(0,2/a.span)
            rows.append(r)
    return Geometry(AXES,np.asarray(rows),base_planes=32)
