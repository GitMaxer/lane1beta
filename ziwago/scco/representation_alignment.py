"""I-26: offline diagnostic state alignment and functional source ranking.
No clock, host writes, label-dependent alignment or runtime decoder.
A paired map needs a reference response to the same calibration cue.
"""
from dataclasses import dataclass
import numpy as np


def _matrix(x):
    a=np.asarray(x,dtype=np.float64)
    if a.ndim!=2 or min(a.shape)<1 or not np.isfinite(a).all():
        raise ValueError('finite nonempty [sample,feature] matrix required')
    return a


def functional_sources(features, labels, zones, ports):
    """Rank per-source age features by repeatable signed class contrast.
    Features [episode,band,source], labels binary, equally sized zones.
    Two chronological halves of training only; no test data accepted.
    """
    x=np.asarray(features,dtype=np.float64);y=np.asarray(labels)
    if x.ndim!=3 or not all(x.shape) or not np.isfinite(x).all() or y.shape!=(len(x),) or not np.isin(y,[0,1]).all() or type(zones) is not int or zones<1 or x.shape[2]%zones or type(ports) is not int or not zones<=ports<=x.shape[2]:
        raise ValueError('invalid calibration data or budget')
    contrasts=[]
    for idx in np.array_split(np.arange(len(x)),2):
        if set(y[idx])!={0,1}:raise ValueError('both classes required in each training half')
        a=x[idx];b=y[idx];contrasts.append((a[b==1].mean(0)-a[b==0].mean(0))/(a.std(0)+.25))
    score=np.maximum(0,contrasts[0]*contrasts[1]).sum(0)
    w=x.shape[2]//zones;out=[]
    for z in range(zones):
        k=ports//zones+int(z<ports%zones);ids=np.arange(z*w,(z+1)*w)
        out.extend(sorted(ids[np.lexsort((ids,-score[ids]))[:k]].tolist()))
    return tuple(out)


@dataclass(frozen=True)
class Alignment:
    mode: str
    source_mean: np.ndarray
    target_mean: np.ndarray
    scale: np.ndarray
    anchors: np.ndarray
    dual: np.ndarray

    def transform(self,x):
        a=_matrix(x)
        if a.shape[1]!=len(self.scale):raise ValueError('feature width mismatch')
        centered=a-self.source_mean
        out=centered*self.scale+self.target_mean
        if self.mode=='paired':out+=centered@self.anchors.T@self.dual
        if not np.isfinite(out).all():raise ValueError('nonfinite aligned features')
        return out

    @property
    def payload_bytes(self):
        return sum(a.nbytes for a in (self.source_mean,self.target_mean,self.scale,self.anchors,self.dual))


def fit_alignment(source,reference,*,mode='moments',ridge=10.,scale_cap=2.):
    """Fit on calibration only. Paired ridge estimates a residual on top of identity.
    Inputs already in old-head coordinates. No labels. Paired reference row order
    must correspond to source row order; caller is responsible for authentic pairing.
    """
    x=_matrix(source);y=_matrix(reference)
    if x.shape[1]!=y.shape[1] or mode not in ('mean','moments','paired') or not np.isfinite(ridge) or ridge<=0 or not np.isfinite(scale_cap) or scale_cap<1 or (mode=='paired' and x.shape!=y.shape):raise ValueError('invalid alignment configuration')
    xm=x.mean(0);ym=y.mean(0);xc=x-xm;yc=y-ym;scale=np.ones(x.shape[1]);anchors=np.empty((0,x.shape[1]));dual=np.empty((0,x.shape[1]))
    if mode=='moments':scale=np.clip((y.std(0)+.1)/(x.std(0)+.1),1/scale_cap,scale_cap)
    if mode=='paired':
        anchors=xc.copy();dual=np.linalg.solve(xc@xc.T+ridge*np.eye(len(xc)),yc-xc)
    values=[np.array(a,copy=True) for a in (xm,ym,scale,anchors,dual)]
    for a in values:a.setflags(write=False)
    return Alignment(mode,*values)
