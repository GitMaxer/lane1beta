"""I-08: confirmed prediction receipts and cold functional SEM selection.
Offline/shadow only. No target access at commit; no host writes or live slot reuse.
Independent first-level contacts only, no SEM recurrent feedback or hierarchy.
"""
from dataclasses import dataclass, replace
from collections import deque
import math
import numpy as np
import torch
from .adaptive_runtime import AdaptiveMesh, Engram
from .language_probe import fit_linear, metrics

@dataclass(frozen=True)
class Receipt:
    ident: int
    tick: int
    outcome_tick: int
    frames: np.ndarray
    target: int

class PredictionLedger:
    def __init__(self,width,classes,capacity=1024):
        if any(type(x) is not int or x<1 for x in (width,classes,capacity)) or classes<2:raise ValueError('invalid ledger dimensions')
        self.width=width;self.classes=classes;self.receipts=deque(maxlen=capacity);self.pending=None;self.last=-1;self.last_outcome=-1
    def commit(self,ident,tick,frames):
        x=np.asarray(frames)
        if (type(ident) is not int or ident<=self.last or type(tick) is not int or tick<=self.last_outcome or self.pending is not None or x.ndim!=2 or x.shape[1]!=self.width or not 1<=len(x)<=256 or not np.all((x==0)|(x==1))):raise ValueError('invalid committed prefix')
        x=np.array(x,dtype=np.uint8,copy=True);x.setflags(write=False);self.pending=(ident,tick,x);self.last=ident
    def resolve(self,ident,tick,target):
        p=self.pending
        if p is None or type(ident) is not int or ident!=p[0] or type(tick) is not int or tick<=p[1] or type(target) is not int or not 0<=target<self.classes:raise ValueError('invalid/duplicate confirmed outcome')
        self.receipts.append(Receipt(p[0],p[1],tick,p[2],target));self.pending=None;self.last_outcome=tick
        return self.receipts[-1]

def _matrix(rows,ports):
    if not rows:raise ValueError('empty receipt set')
    return torch.tensor(np.stack([r.frames[:,ports].reshape(-1) for r in rows]),dtype=torch.float32)

def fit_head(rows,ports,classes,*,l2=.1,steps=100):
    x=_matrix(rows,ports);mu=x.mean(0);sd=x.std(0,unbiased=False).clamp_min(.1)
    def transform(a):
        z=((a-mu)/sd).clamp(-8,8);return torch.cat((z,torch.ones((len(z),1))),dim=1)
    w=fit_linear(transform(x),[r.target for r in rows],classes,steps=steps,l2=l2)
    return lambda r: transform(_matrix(r,ports))@w

def score(fit,validation,ports,classes,**kwargs):
    return metrics(fit_head(fit,ports,classes,**kwargs)(validation),[r.target for r in validation])

def choose(fit,validation,base_width,candidates,budget,classes,*,min_gain=.015,l2=.1,steps=100):
    """Forward selection by refitted decoder validation NLL; test not an argument."""
    fit,validation=tuple(fit),tuple(validation);candidates=tuple(sorted(candidates))
    if not fit or not validation or max(r.outcome_tick for r in fit)>=min(r.tick for r in validation):raise ValueError('chronological disjoint fit and validation required')
    if type(budget) is not int or budget<0 or type(base_width) is not int or base_width<1 or len(set(candidates))!=len(candidates) or any(type(c) is not int or not base_width<=c<fit[0].frames.shape[1] for c in candidates) or not math.isfinite(min_gain) or min_gain<0:raise ValueError('invalid selection budget')
    base=list(range(base_width));chosen=[];history=[];kwargs=dict(l2=l2,steps=steps)
    baseline=score(fit,validation,base,classes,**kwargs);current=baseline['loss']
    while len(chosen)<budget and len(chosen)<len(candidates):
        comparisons=[]
        for c in candidates:
            if c in chosen:continue
            v=score(fit,validation,base+chosen+[c],classes,**kwargs)
            comparisons.append(dict(slot=c,loss=v['loss'],gain=current-v['loss'],accuracy=v['accuracy']))
        best=min(comparisons,key=lambda x:(x['loss'],x['slot']));accepted=best['gain']>=min_gain
        history.append(dict(current_loss=current,candidates=comparisons,accepted=accepted,best=best['slot']))
        if not accepted:break
        chosen.append(best['slot']);current=best['loss']
    return dict(selected=chosen,baseline=baseline,validation_loss=current,history=history)

def cold_consolidate(scout,slots):
    """New frozen mesh, preserve chemical zones, compact before fresh head fitting.
    Only single-stream independent first-level SEM contacts, not live mutation.
    """
    if not isinstance(scout,AdaptiveMesh) or len(scout.banks)!=1 or scout.adaptive.hierarchy or scout._streams[0].recurrent or scout.banks[0]['pending'] is not None:raise ValueError('only independent cold SEM consolidation')
    slots=tuple(slots);bank=scout.banks[0];available={c.slot:c for c in bank['contacts'][0].values()}
    if len(set(slots))!=len(slots) or any(type(s) is not int or s not in available for s in slots):raise ValueError('unknown/duplicate SEM slot')
    c=scout._streams[0];zones=c.population_zones.copy();mapping={old:scout.base_width+i for i,old in enumerate(slots)}
    for old,new in mapping.items():zones[new]=c.population_zones[old]
    result=AdaptiveMesh(scout.cfg,c.edges,adaptive=replace(scout.adaptive,grow=False),stream_ids=scout.stream_ids,pairs=c.pairs,population_zones=zones,start_tick=scout.start_tick)
    for old,new in mapping.items():
        e=available[old];result.banks[0]['contacts'][0][e.pair]=Engram(new,e.pair,e.weight,e.stability,e.utility)
    result.imported_memory=True
    return result,mapping
