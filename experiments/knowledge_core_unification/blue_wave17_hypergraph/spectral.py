"""Sparse ternary character geometry for source-acquired hyperedges.

This is a calibrated *predictive* representation of a probability law, not
lossless source memory. Exact source counts remain in the sealed HKB-derived
model, and no inferred value is admitted as fact. For each 3-ary hyperedge,
Fourier characters separate interaction orders and contract partial cues
without reconstructing a full probability table at inference.
"""
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import weakref
import numpy as np
from ..hkb.contract import encode,require
from .hypergraph import Model, observations, _cohort, _validate_disjoint

_ROOT=np.exp(2j*np.pi/3)
_ISSUED={}

def _negative(index):return tuple((-i)%3 for i in index)

def _order(index):return sum(i!=0 for i in index)

@dataclass(frozen=True)
class Spectrum:
    axes:tuple
    # One representative per conjugate pair. DC=1 implicitly.
    terms:tuple
    floor:float
    def coefficients(self):
        d=len(self.axes);yield (0,)*d,1.+0j
        for i,re,im in self.terms:
            z=complex(re,im);yield i,z;yield _negative(i),z.conjugate()
    def dense(self):
        a=np.zeros((3,)*len(self.axes),complex)
        for i,z in self.coefficients():a[i]=z
        return np.fft.ifftn(a).real
    @property
    def bytes(self):
        # Optimistic numeric payload only: one byte per ternary index (<=8
        # facets -> 6561, uses uint16), complex128, one shared DC implicit.
        return len(self.terms)*18


def candidate(block,alpha,k,*,floor=1e-9,mode="largest"):
    p=block.array(alpha);f=np.fft.fftn(p);dim=len(block.axes)
    terms=[(i,f[i]) for i in product(range(3),repeat=dim) if i!= (0,)*dim and i<_negative(i)]
    require(type(k) is int and 0<=k<=len(terms),"bounded spectral terms")
    if mode=="largest":terms.sort(key=lambda t:(-abs(t[1]),t[0]))
    elif mode=="low_order":terms.sort(key=lambda t:(_order(t[0]),-abs(t[1]),t[0]))
    else:raise ValueError("mode")
    terms=terms[:k]
    raw=Spectrum(block.axes,tuple((i,float(z.real),float(z.imag)) for i,z in terms),floor)
    p=raw.dense();u=1/p.size;m=float(p.min())
    # Shrink all non-DC terms uniformly to ensure valid distribution, while
    # retaining character sparsity. Never clip or rewrite source counts.
    scale=min(1.,(u-floor)/(u-m)) if m<floor else 1.
    result=Spectrum(block.axes,tuple((i,r*scale,j*scale) for i,r,j in raw.terms),floor)
    q=result.dense();require(q.min()>=floor-1e-12 and abs(q.sum()-1)<1e-12,"invalid spectral probability")
    return result


def _nll(p,rows,axes):return -np.log(p[tuple(rows[:,axes].T)])

@dataclass(frozen=True)
class SpectralPlan:
    source_model:str
    spectra:tuple
    calibration:tuple
    def digest(self):return sha256(encode(dict(source=self.source_model,spectra=[(s.axes,s.terms,s.floor) for s in self.spectra],calibration=self.calibration))).hexdigest()
    @property
    def bytes(self):return sum(s.bytes for s in self.spectra)


def _seal(plan):
    i=id(plan);_ISSUED[i]=(weakref.ref(plan,lambda _,i=i:_ISSUED.pop(i,None)),plan.digest());return plan

def fit_spectral(owner,model,fit_queries,cal_queries,*,mode='largest'):
    require(type(model) is Model and model.current(owner),"current issued count model")
    f=observations(owner,fit_queries,model.facets,'fit');c=observations(owner,cal_queries,model.facets,'validate');_validate_disjoint(f,c)
    require(model.cohort_digest==_cohort(f,c),"wrong model cohort")
    pins=sha256(encode([(p.entity,p.pins) for p in (*f,*c)])).hexdigest();require(pins==model.source_digest,"calibration source revision mismatch")
    y=np.asarray([r.labels for r in c]);spectra=[];metrics=[]
    for block in model.blocks:
        full=(3**len(block.axes)-1)//2
        # All sizes for smaller blocks; bounded geometric candidate grid for larger.
        ks=range(full+1) if full<=40 else sorted({0,1,2,4,8,16,32,64,128,256,full}&set(range(full+1)))
        best=None;rows=[]
        for k in ks:
            s=candidate(block,model.alpha,k,mode=mode);loss=_nll(s.dense(),y,block.axes);rows.append((s,loss))
            if best is None or loss.mean()<best[1].mean():best=(s,loss)
        # One standard-error against best paired CAL loss: choose simplest
        # noninferior candidate on CAL only, disclose HELD consequences.
        selected=best
        for s,loss in rows:
            delta=loss-best[1];margin=float(delta.std(ddof=1)/np.sqrt(len(y)))
            if float(delta.mean())<=margin+1e-12:selected=(s,loss);break
        spectra.append(selected[0]);metrics.append((len(selected[0].terms),full,float(selected[1].mean()),float(best[1].mean()),float(_nll(block.array(model.alpha),y,block.axes).mean())))
    require(model.current(owner),"owner changed during spectral selection")
    return _seal(SpectralPlan(model.digest(),tuple(spectra),tuple(metrics)))


def joint(owner,model,plan,cue,targets,*,location):
    """Direct contraction of character sums, no dense intermediate field.

    Sum unknown non-target variables -> zero character frequencies on those
    axes. Known cue fixes a phase. Targets retain character factors. Normalize
    by total conditional mass. The source count gate rejects novel observed
    strata (no extrapolation as fact).
    """
    row=_ISSUED.get(id(plan))
    if not model.current(owner) or row is None or row[0]() is not plan or row[1]!=plan.digest() or plan.source_model!=model.digest():return 'stale',None
    if location!=model.location:return 'wrong_scope',None
    require(type(cue) is dict and all(type(i) is int and i in model.facets and type(v) is int and 0<=v<3 for i,v in cue.items()),"strict cue")
    require(type(targets) is tuple and len(targets)>0 and len(set(targets))==len(targets) and all(type(i) is int and i in model.facets and i not in cue for i in targets),"strict targets")
    out=np.ones((3,)*len(targets))
    for block,spectrum in zip(model.blocks,plan.spectra,strict=True):
        axes=tuple(model.facets[i] for i in block.axes)
        observed=tuple(cue.get(i,slice(None)) for i in axes)
        # Count support only: verify source witness; no decoded probabilities
        # enter spectral contraction. This O(3^block) gate is included in cost.
        if np.asarray(block.counts).reshape((3,)*len(axes))[observed].sum()<=0:return 'unobserved_cue_stratum',None
        keep=tuple(i for i in targets if i in axes)
        if not keep:continue
        q=np.zeros((3,)*len(keep),complex)
        for i,z in spectrum.coefficients():
            if any(k and axis not in cue and axis not in keep for axis,k in zip(axes,i)):continue
            phase=sum(k*cue[axis] for axis,k in zip(axes,i) if axis in cue)
            term=np.full(q.shape,z*_ROOT**phase,complex)
            for j,axis in enumerate(keep):
                k=i[axes.index(axis)];shape=[1]*len(keep);shape[j]=3
                term*=(_ROOT**(k*np.arange(3))).reshape(shape)
            q+=term
        require(np.max(np.abs(q.imag))<1e-9 and q.real.min()>=-1e-10 and q.real.sum()>0,"spectral contraction invalid")
        real=np.maximum(q.real,0.);real/=real.sum();out*=real.reshape(tuple(3 if i in keep else 1 for i in targets))
    require(model.current(owner),"owner changed during spectral joint")
    return 'inferred_candidate_only',out
