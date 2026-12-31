"""M23: noisy intervention discovery using local replicate spectrum and shared
low-rank basis, no known number of world axes. Candidate-only. Calibration is
independent and does not change model coefficients. No factual or native claim.
"""
from dataclasses import dataclass,field
import numpy as np
from .intervention_geometry import _pin,_key,Observation,Prediction

@dataclass(frozen=True)
class LowRankChart:
    width:int
    basis:tuple
    aliases:tuple
    evidence:tuple
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def current(self):return self._seal==self.digest()
    def digest(self):return _pin(('lowrank-intervention.v1',self.width,self.basis,self.aliases,self.evidence))
    def predict(self,keys,*,expected_digest):
        if not self.current() or expected_digest!=self.digest():return Prediction('foreign_generation',None)
        if type(keys) is not tuple or not 1<=len(keys)<=8:raise ValueError('composition budget')
        for k in keys:_key(k)
        table={k:(v,p) for k,v,p in self.aliases}
        if any(k not in table for k in keys):return Prediction('unknown',None)
        coef=np.zeros(len(self.basis));pins=set(self.evidence)
        for k in keys:
            v,p=table[k];coef+=np.asarray(v);pins.update(p)
        return Prediction('candidate',tuple(map(float,coef@np.asarray(self.basis))),tuple(sorted(pins)))


def _stats(data):
    x=np.asarray([r.delta() for r in data]);mu=x.mean(axis=0);e=x-mu
    # For isotropic independent measurement error all nonzero singular values
    # of the within-phrase residual should be approximately equal in high d.
    # Coherent rank-one residual is evidence against one stable intervention.
    eigen=np.linalg.eigvalsh(e@e.T)[1:]
    lo=float(np.median(eigen[:-1])) if len(eigen)>1 else float(eigen[0])
    top=float(eigen[-1]);ratio=top/max(lo,1e-18)
    variance=max(lo,0.)/x.shape[1]
    return mu,ratio,variance,float((e*e).sum()/(len(x)*(len(x)-1)))


def fit(fr,cr,*,spectral_ratio=2.2,edge_scale=1.15,bias_limit=.12):
    fr,cr=tuple(fr),tuple(cr);allrows=fr+cr
    if not fr or not cr or len(allrows)>4096 or any(type(r) is not Observation for r in allrows):raise ValueError('bounded evidence')
    if len({r.group for r in allrows})!=len(allrows):raise ValueError('source overlap')
    width=len(fr[0].before)
    if any(len(r.before)!=width for r in allrows):raise ValueError('width mismatch')
    if not 1<spectral_ratio<16 or not 1<=edge_scale<=3 or not 0<bias_limit<1:raise ValueError('gate bounds')
    parts=[]
    for rows in (fr,cr):
        groups={}
        for r in rows:groups.setdefault(r.key,[]).append(r)
        parts.append({k:(_stats(v),v) for k,v in groups.items() if len(v)>=4})
    f,c=parts
    # The null/near-zero group is rejected by an effect-size gate relative to
    # observed residual noise, not by recognizing its spelling.
    def stable(stat):
        mean,ratio,variance,noise_mean=stat
        return ratio<=spectral_ratio and np.linalg.norm(mean)>3*np.sqrt(max(noise_mean,1e-18))
    training=[k for k,(stat,rows) in sorted(f.items()) if stable(stat)]
    if not training:return _issue(LowRankChart(width,(),(),()))
    means=np.asarray([f[k][0][0] for k in training]);_,sv,vt=np.linalg.svd(means,full_matrices=False)
    # Unequal replicate count is handled conservatively via max estimated
    # per-coordinate variance of the mean. This edge is heuristic, NOT a CI.
    noise=max(np.sqrt(f[k][0][2]/len(f[k][1])) for k in training)
    edge=edge_scale*noise*(np.sqrt(width)+np.sqrt(len(training)))
    rank=int(np.count_nonzero(sv>max(edge,1e-12)))
    if not rank:return _issue(LowRankChart(width,(),(),()))
    basis=vt[:rank];rows=[]
    for k in training:
        if k not in c or not stable(c[k][0]):continue
        v=f[k][0][0]@basis.T;prediction=v@basis
        mean,ratio,var,noise_mean=c[k][0]
        # Cross-validation checks the prediction in full sensor space.
        bias2=float(((mean-prediction)**2).sum())-noise_mean
        if max(bias2,0.)>(bias_limit*np.linalg.norm(prediction))**2:continue
        rows.append((k,tuple(map(float,v)),tuple(sorted(r.digest() for r in c[k][1]))))
    pins=tuple(sorted(r.digest() for k in training for r in f[k][1]))
    return _issue(LowRankChart(width,tuple(tuple(map(float,v)) for v in basis),tuple(rows),pins))


def _issue(chart):
    object.__setattr__(chart,"_seal",chart.digest());return chart
