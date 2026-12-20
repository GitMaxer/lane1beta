"""Bounded pre-outcome availability diagnostic, not a second action decoder.
Fit only on completed past outcomes; prediction sees telemetry and old logits.
No host mutation, no autonomous recovery, no claim of causal diagnosis.
"""
from dataclasses import dataclass
import numpy as np

NAMES=('confidence','release','activity','novelty','recent')

def evidence(probabilities, release, frames, age, references):
    p=np.asarray(probabilities,dtype=np.float64); r=np.asarray(release,dtype=np.float64)
    f=np.asarray(frames); a=np.asarray(age); ref=np.asarray(references)
    if (p.ndim!=1 or len(p)<2 or not np.isfinite(p).all() or np.any(p<0) or not np.isclose(p.sum(),1)
        or r.ndim!=1 or not len(r) or not np.isfinite(r).all() or np.any((r<0)|(r>1))
        or f.ndim!=2 or not f.size or a.ndim!=2 or not a.size or f.shape[1]!=a.shape[1]
        or ref.ndim!=3 or not len(ref) or ref.shape[1:]!=a.shape
        or any(not np.all((v==0)|(v==1)) for v in (f,a,ref))):
        raise ValueError('invalid pre-outcome evidence')
    # Jaccard distance avoids high apparent similarity from joint silence.
    b=a.astype(bool); q=ref.astype(bool); union=(q|b).sum(axis=(1,2)); inter=(q&b).sum(axis=(1,2))
    similarity=np.divide(inter,union,out=np.zeros(len(q),dtype=float),where=union>0)
    return np.array([p.max(),r.mean(),f.mean(),1-similarity.max(),a[0].mean()],dtype=float)

def _matrix(x):
    a=np.asarray(x,dtype=float)
    if a.ndim!=2 or a.shape[1]!=len(NAMES) or not len(a) or not np.isfinite(a).all() or np.any((a<0)|(a>1)):
        raise ValueError('invalid evidence matrix')
    return a

def _sigmoid(z):return 1/(1+np.exp(-np.clip(z,-40,40)))

@dataclass(frozen=True)
class AvailabilityModel:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    columns: tuple
    def confidence(self,x):
        a=_matrix(x)[:,self.columns]; z=(a-self.mean)/self.scale
        return _sigmoid(np.c_[np.clip(z,-5,5),np.ones(len(z))]@self.weights)
    @property
    def payload_bytes(self):return self.mean.nbytes+self.scale.nbytes+self.weights.nbytes

def fit(x,correct,*,columns=tuple(range(len(NAMES))),ridge=4.):
    x=_matrix(x); y=np.asarray(correct); columns=tuple(columns)
    if y.shape!=(len(x),) or not np.all((y==0)|(y==1)) or not columns or len(set(columns))!=len(columns) or any(type(i) is not int or not 0<=i<len(NAMES) for i in columns) or not np.isfinite(ridge) or ridge<=0:
        raise ValueError('invalid completed outcomes or fit policy')
    a=x[:,columns];mu=a.mean(0);sd=np.maximum(a.std(0),.02);z=np.c_[np.clip((a-mu)/sd,-5,5),np.ones(len(a))];w=np.zeros(z.shape[1]);pen=np.full(len(w),ridge);pen[-1]=.1
    for _ in range(40):
        p=_sigmoid(z@w);grad=z.T@(p-y)+pen*w;H=z.T@((p*(1-p))[:,None]*z)+np.diag(pen);delta=np.linalg.solve(H,grad);w-=delta
        if np.max(np.abs(delta))<1e-9:break
    for v in (mu,sd,w):v.setflags(write=False)
    return AvailabilityModel(mu,sd,w,columns)

def calibrate_threshold(confidence,awake,coverage=.75):
    """Set operating point from earlier calibration telemetry, no labels."""
    s=np.asarray(confidence,dtype=float); a=np.asarray(awake)
    if s.ndim!=1 or a.shape!=s.shape or not np.isfinite(s).all() or np.any((s<0)|(s>1)) or not np.all((a==0)|(a==1)) or not a.any() or not 0<coverage<=1:raise ValueError('invalid calibration')
    v=np.sort(s[a.astype(bool)])[::-1];return float(v[int(np.ceil(coverage*len(v)))-1])

def admit(confidence,awake,threshold):
    s=np.asarray(confidence,dtype=float);a=np.asarray(awake)
    if s.ndim!=1 or a.shape!=s.shape or not np.isfinite(s).all() or np.any((s<0)|(s>1)) or not np.all((a==0)|(a==1)) or not np.isfinite(threshold) or not 0<=threshold<=1:raise ValueError('invalid decision')
    return (s>=threshold)&a.astype(bool)
