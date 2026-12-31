"""M20: candidate-only semantic-axis discovery from paired, unlabeled measurements.

No world class/axis ID in any observation. A lexical key identifies the observed
intervention phrase, not its meaning. Directions are learned from pre/post sensor
measurements; source-disjoint calibration is mandatory. Detached research, not a
replacement for ExperienceCore or an authorization to execute the predicted act.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np


def _pin(x):
    return sha256(json.dumps(x,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _key(x):
    if type(x) is not tuple or not 1<=len(x)<=32 or any(type(v) is not int or not 0<=v<50257 for v in x):
        raise ValueError('bounded observed BPE phrase')
    return x


def _point(x):
    if type(x) is not tuple or len(x) not in (256,512) or any(type(v) not in (float,int) or not np.isfinite(v) for v in x):
        raise ValueError('finite bounded sensor state')
    a=np.asarray(x,dtype=np.float64)
    if np.max(np.abs(a))>1e6:raise ValueError('sensor magnitude')
    return a


@dataclass(frozen=True)
class Observation:
    group:str
    key:tuple
    before:tuple
    after:tuple
    def __post_init__(self):
        if type(self.group) is not str or not self.group or len(self.group)>128:raise ValueError('source group')
        _key(self.key)
        if _point(self.before).shape!=_point(self.after).shape:raise ValueError('width mismatch')
    def delta(self):return _point(self.after)-_point(self.before)
    def digest(self):return _pin((self.group,self.key,self.before,self.after))


def _unit(a):
    n=float(np.linalg.norm(a))
    return (a/n,n) if n>1e-8 else (None,n)


def _match(a,axes,threshold,margin):
    if a is None or not len(axes):return None
    scores=np.asarray(axes)@a
    order=np.argsort(-np.abs(scores),kind='stable')
    i=int(order[0]);s=float(scores[i])
    if abs(s)<threshold or (len(order)>1 and abs(s)-abs(float(scores[order[1]]))<margin):return None
    return i,1 if s>0 else -1


@dataclass(frozen=True)
class Prediction:
    status:str
    vector:tuple|None
    source_pins:tuple=()
    execution_permitted:bool=False


class Chart:
    """Immutable public value tuples; always compare trusted generation on read."""
    def __init__(self,width,axes,rows,source_pins):
        self.width=width;self.axes=tuple(tuple(map(float,a)) for a in axes)
        self.rows=tuple(rows);self.source_pins=tuple(source_pins);self._seal=None
    def current(self):return self._seal==self.digest()
    def digest(self):return _pin(('intervention-geometry.v1',self.width,self.axes,self.rows,self.source_pins))
    def predict(self,keys,*,expected_digest):
        if not self.current() or self.digest()!=expected_digest:return Prediction('foreign_generation',None)
        if type(keys) is not tuple or not 1<=len(keys)<=8:raise ValueError('bounded composition')
        for k in keys:_key(k)
        table={k:(i,s,m,pins) for k,i,s,m,pins in self.rows}
        if any(k not in table for k in keys):return Prediction('unknown',None)
        v=np.zeros(self.width);pins=set()
        for k in keys:
            i,s,m,receipts=table[k];v+=np.asarray(self.axes[i])*(s*m);pins.update(receipts)
        return Prediction('candidate',tuple(map(float,v)),tuple(sorted(pins)))


def fit(fit_rows,cal_rows,*,threshold=.93,margin=.10,min_fit=3,min_cal=2,cluster_threshold=None,cal_bias_limit=None):
    """Discover axes using only directional agreement. Keep all explicit failure
    modes (no effect, ambiguous direction, conflicting lexical correspondences).
    The fixed-angle gate is a model assumption, not calibrated causal certainty.
    """
    fr,cr=tuple(fit_rows),tuple(cal_rows);allrows=fr+cr
    if not fr or not cr or len(allrows)>4096 or any(type(r) is not Observation for r in allrows):raise ValueError('bounded independent observations')
    if len({r.group for r in allrows})!=len(allrows):raise ValueError('source group overlap')
    if len({r.digest() for r in allrows})!=len(allrows):raise ValueError('duplicate evidence')
    width=len(fr[0].before)
    if any(len(r.before)!=width for r in allrows):raise ValueError('mixed width')
    if not 0<margin<threshold<1 or type(min_fit) is not int or min_fit<2 or type(min_cal) is not int or min_cal<1:raise ValueError('calibration contract')
    coarse=threshold if cluster_threshold is None else cluster_threshold
    if cal_bias_limit is not None and min_cal<2:raise ValueError("bias gate requires replicate CAL")
    if not 0<coarse<=threshold or (cal_bias_limit is not None and not 0<cal_bias_limit<1):raise ValueError('coarse/CAL gate')
    # Deterministic complete-link directional clusters: a mixed or noisy point
    # cannot chain two unrelated axes through an intermediate vector.
    normalized=[_unit(r.delta()) for r in fr]
    clusters=[]
    for i,(u,n) in enumerate(normalized):
        if u is None:continue
        matches=[]
        for ix,c in enumerate(clusters):
            sim=[float(u@normalized[j][0]) for j in c]
            if all(abs(s)>=coarse for s in sim):matches.append(ix)
        if len(matches)==1:clusters[matches[0]].append(i)
        elif not matches:clusters.append([i])
    axes=[]
    for c in clusters:
        if len(c)<min_fit:continue
        u=normalized[c[0]][0]
        v=sum((np.sign(float(u@normalized[j][0]))*normalized[j][0] for j in c),np.zeros(width))
        a,_=_unit(v)
        if a is not None:axes.append(a)
    votes={};cal={}
    for r,(u,n) in zip(fr,normalized):votes.setdefault(r.key,[]).append((_match(u,axes,threshold,margin),n,r.digest()))
    for r in cr:
        u,n=_unit(r.delta());cal.setdefault(r.key,[]).append((_match(u,axes,threshold,margin),n,r.digest()))
    check_vectors={k:[r.delta() for r in cr if r.key==k] for k in cal}
    rows=[]
    for k,data in sorted(votes.items()):
        checks=cal.get(k,[])
        if len(data)<min_fit or len(checks)<min_cal:continue
        target=data[0][0]
        if target is None or any(v!=target for v,n,p in data+checks):continue
        i,s=target
        mag=float(np.median([n for _,n,_ in data]))
        # Magnitude independently verified; no fitting on CAL. Relative
        # variation beyond 15% is unqualified rather than averaged silently.
        if any(abs(n-mag)>.15*mag for _,n,_ in checks):continue
        if cal_bias_limit is not None:
            vals=np.asarray(check_vectors[k]);center=vals.mean(axis=0)
            # Unbiased estimate of squared systematic error under independent,
            # zero-mean measurement noise. This is a gate, not a confidence bound.
            noise_mean=float(((vals-center)**2).sum()/(len(vals)*(len(vals)-1)))
            bias2=float(((center-s*mag*axes[i])**2).sum())-noise_mean
            if max(bias2,0.)>(cal_bias_limit*mag)**2:continue
        rows.append((k,i,s,mag,tuple(sorted(p for _,_,p in data+checks))))
    # Keep axes even when no lexical alias qualified, for explicit diagnosis.
    chart=Chart(width,axes,rows,tuple(sorted(r.digest() for r in allrows)))
    chart._seal=chart.digest();return chart
