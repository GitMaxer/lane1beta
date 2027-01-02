"""Experimental local unit-complex orientation; explicit paired anchors only."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment


def _unit(a):
    x=np.asarray(a,dtype=np.complex128)
    if x.ndim!=2 or not x.size or not np.isfinite(x).all() or not np.allclose(abs(x),1,atol=2e-12,rtol=0):
        raise ValueError('expected finite unit-complex planes')
    return x


def _weights(groups,n):
    g=np.asarray(groups)
    if g.ndim!=1 or len(g)!=n or len(set(g))<2:raise ValueError('independent selected groups required')
    w=np.asarray([1/np.sum(g==k) for k in g])
    return w/w.sum()


@dataclass(frozen=True)
class PhaseMap:
    permutation: tuple
    rotor: tuple
    resultant: tuple
    def apply(self,x):
        x=_unit(x)
        if x.shape[1]!=len(self.permutation):raise ValueError('wrong phase width')
        return x[:,self.permutation]*np.asarray(self.rotor)
    @property
    def parameter_bytes(self):
        return len(self.rotor)*16+(0 if self.permutation==tuple(range(len(self.rotor)))else 4*len(self.rotor))


def fit_orientation(x,y,groups,*,permute=False,min_resultant=1e-12):
    x,y=_unit(x),_unit(y)
    if x.shape!=y.shape or not 0<min_resultant<=1:raise ValueError('incompatible paired geometry')
    w=_weights(groups,len(x));d=x.shape[1]
    # Weighted complex cross resultant; y_j = rotor_j x_pi(j).
    if permute:
        c=x.conj().T@(w[:,None]*y);i,j=linear_sum_assignment(-abs(c));p=np.empty(d,dtype=int);p[j]=i;r=c[p,np.arange(d)]
    else:
        p=np.arange(d);r=np.sum(w[:,None]*x.conj()*y,axis=0)
    strength=abs(r)
    if np.any(strength<min_resultant):raise ValueError('phase orientation unresolved')
    return PhaseMap(tuple(map(int,p)),tuple(r/strength),tuple(strength))


def real_planes(x):
    return np.concatenate((x.real,x.imag),axis=-1)


def complex_planes(x):
    a=np.asarray(x);d=a.shape[-1]//2
    return a[...,:d]+1j*a[...,d:]


def fit_complex_diagonal(x,y,g,*,affine=False,ridge=0.):
    x,y=_unit(x),_unit(y);w=_weights(g,len(x));xm=w@x if affine else np.zeros(x.shape[1]);ym=w@y if affine else np.zeros(y.shape[1]);xc=x-xm;yc=y-ym
    a=np.sum(w[:,None]*xc.conj()*yc,axis=0)/(np.sum(w[:,None]*abs(xc)**2,axis=0)+ridge+1e-15)
    return a,ym-a*xm


def centered_complex_error(pred,target):
    return np.mean(abs(pred-target)**2,axis=-1)
