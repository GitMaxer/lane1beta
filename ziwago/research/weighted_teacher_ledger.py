"""Authenticated weighted exact teacher-row revisions and folded full-vocab solve.

Retains actual row coordinates and weights, no rank truncation or inferred
missing teaching positions. Fold only output storage, never native score path.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from ziwago.organism.trainer_handoff import data_sha256
from .native_continual import TrainingCapture

def receipt(capture,weights):
    if type(capture) is not TrainingCapture or weights.shape!=(len(capture.features),) or weights.dtype!=torch.float64 or weights.device.type!="cpu" or not bool(torch.isfinite(weights).all() and (weights>0).all()):raise ValueError("invalid native teacher receipt")
    # Bind metadata, full observed payload and sample weights BEFORE writes.
    return data_sha256((vars(capture),weights))

@dataclass(frozen=True)
class FoldedWeightedProjector:
    vocab:tuple
    support:torch.Tensor
    values:torch.Tensor
    common:torch.Tensor
    source_sha256:str
    def materialize(self):
        w=self.common[:,None].expand(-1,len(self.vocab)).clone();w[:,self.support]=self.values;return w
    def tensor_bytes(self):
        return sum(t.numel()*t.element_size() for t in (self.support,self.values,self.common))

class WeightedTeacherLedger:
    def __init__(self,vocab,coordinates,width,*,ridge=.01,max_rows=4096):
        if len(set(vocab))!=len(vocab) or len(vocab)<2 or not coordinates or type(width) is not int or width<1 or not math.isfinite(ridge) or ridge<=0 or type(max_rows) is not int or max_rows<1:raise ValueError("invalid native teacher owner")
        self.vocab=tuple(vocab);self.coordinates=coordinates;self.width=width;self.ridge=ridge;self.max_rows=max_rows;self.active={};self.used=set()
    def sha256(self):
        return data_sha256(dict(vocab=self.vocab,coordinates=self.coordinates,width=self.width,ridge=self.ridge,active=tuple((key,r,x,y,w) for key,(r,x,y,w) in self.active.items()),used=tuple(sorted(self.used))))
    def revise(self,add=(),retract=(),*,expected_sha256):
        if expected_sha256!=self.sha256() or not (add or retract):raise ValueError("stale or empty teacher state")
        active=self.active.copy();used=self.used.copy()
        for key,digest in retract:
            if key not in active or active[key][0]!=digest:raise ValueError("unbound original teacher retraction")
            del active[key]
        for c,w,digest in add:
            if (type(c) is not TrainingCapture or c.case_id in active or c.case_id in used or not len(c.features)
                or c.vocabulary!=self.vocab or c.coordinates_sha256!=self.coordinates or c.features.shape[1]!=self.width
                or c.observed_positions!=len(c.features)+c.eventless_positions or c.targets.shape!=(len(c.features),)
                or not bool(torch.isfinite(c.features).all() and (c.features.norm(dim=1)>0).all()) or not set(c.targets.tolist())<=set(self.vocab)
                or receipt(c,w)!=digest):raise ValueError("unbound teacher payload")
            active[c.case_id]=(digest,c.features.detach().clone(),c.targets.detach().clone(),w.detach().clone());used.add(c.case_id)
        if not active or sum(len(r[1]) for r in active.values())>self.max_rows:raise ValueError("empty or over-budget teacher owner")
        candidate=self._solve(active)
        self.active,self.used=active,used
        return candidate
    def _solve(self,active):
        x=torch.cat([v[1] for v in active.values()]);y=torch.cat([v[2] for v in active.values()]);scale=torch.cat([v[3] for v in active.values()]).sqrt()
        a=x.double()*scale[:,None];k=a@a.T;k.diagonal().add_(self.ridge);factor=torch.linalg.cholesky(k)
        label=torch.tensor([self.vocab.index(t) for t in y.tolist()],dtype=torch.int64);support=torch.unique(label,sorted=True)
        rhs=(-scale[:,None]/len(self.vocab)).expand(-1,len(support)).clone()
        positions=torch.searchsorted(support,label);rhs[torch.arange(len(label)),positions]+=scale
        values=(a.T@torch.cholesky_solve(rhs,factor)).to(x.dtype);common=(a.T@torch.cholesky_solve((-scale/len(self.vocab))[:,None],factor))[:,0].to(x.dtype)
        if not bool(torch.isfinite(values).all() and torch.isfinite(common).all()):raise ValueError("nonfinite folded teacher solution")
        return FoldedWeightedProjector(self.vocab,support,values,common,data_sha256(tuple((key,v[0]) for key,v in active.items())))
    def solve(self):return self._solve(self.active)
    def report(self):
        return dict(active=len(self.active),rows=sum(len(r[1]) for r in self.active.values()),row_tensor_bytes=sum(t.numel()*t.element_size() for r in self.active.values() for t in r[1:]),tombstones=len(self.used)-len(self.active))
