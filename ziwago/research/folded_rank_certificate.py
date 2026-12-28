"""Research-only strict raw winner bound from authenticated folded teacher W.

No full-vocab index, dense materialization, raw scores or runtime permission.
Support columns are explicit; all other columns share one common vector.
"""
from __future__ import annotations
import torch
from ziwago.organism.trainer_handoff import data_sha256
from .weighted_teacher_ledger import FoldedWeightedProjector

def digest(f):
    return data_sha256((f.vocab,f.support,f.values,f.common,f.source_sha256))

class FoldedRankCertificate:
    def __init__(self,f,expected_sha256):
        if (type(f) is not FoldedWeightedProjector or digest(f)!=expected_sha256 or
            len(f.vocab)<2 or len(set(f.vocab))!=len(f.vocab) or f.support.dtype!=torch.int64 or f.support.ndim!=1 or
            f.values.dtype!=torch.float32 or f.common.dtype!=torch.float32 or f.common.ndim!=1 or
            f.values.shape!=(len(f.common),len(f.support)) or len(f.common)<1 or
            any(t.device.type!="cpu" for t in (f.support,f.values,f.common)) or
            not bool(torch.isfinite(f.values).all() and torch.isfinite(f.common).all())):
            raise ValueError("unbound folded teacher W")
        support=f.support.tolist()
        if support!=sorted(set(support)) or any(i<0 or i>=len(f.vocab) for i in support):raise ValueError("invalid explicit vocabulary support")
        absent=len(f.vocab)-len(support);self.vocab_length=len(f.vocab);self.source_sha256=f.source_sha256;self.folded_sha256=expected_sha256
        self.columns=f.values.double().clone();self.counts=[1]*len(support);self.indices=support.copy()
        if absent:
            self.columns=torch.cat((self.columns,f.common.double()[:,None]),1);self.counts.append(absent)
            selected=set(support);self.indices.append(next(i for i in range(len(f.vocab)) if i not in selected) if absent==1 else None)
        self.abs=self.columns.abs();self.counts=torch.tensor(self.counts,dtype=torch.int64);self.width=len(f.common)
        u=2.**-24;u64=2.**-53;k=2*self.width
        if k*u>=.5 or bool(((self.abs>0)&(self.abs<torch.finfo(torch.float32).tiny)).any()):raise ValueError("outside supported float32 bound")
        self.gamma=k*u/(1-k*u);self.gamma64=k*u64/(1-k*u64)
        self.snapshot_sha=data_sha256((self.columns,self.abs,self.counts,self.indices))
    def current(self,f):
        return type(f) is FoldedWeightedProjector and digest(f)==self.folded_sha256 and self.snapshot_sha==data_sha256((self.columns,self.abs,self.counts,self.indices))
    @torch.no_grad()
    def certify(self,x):
        if data_sha256((self.columns,self.abs,self.counts,self.indices))!=self.snapshot_sha:raise ValueError("detached folded certificate changed")
        if (x.ndim not in (1,2) or x.shape[-1]!=self.width or x.dtype!=torch.float32 or x.device.type!="cpu"
            or torch.get_float32_matmul_precision()!="highest" or not bool(torch.isfinite(x).all())):raise ValueError("unsupported observed CPU feature")
        a=x.double().reshape(-1,self.width);absx=a.abs();tiny=torch.finfo(torch.float32).tiny
        if bool(((absx>0)&(absx<tiny)).any()) or float(absx.max()*self.abs.max())*self.width>torch.finfo(torch.float32).max/2:raise ValueError("outside supported float32 range")
        exact=a@self.columns;sumabs=absx@self.abs
        err=(self.gamma+self.gamma64*(1+self.gamma))*sumabs/(1-self.gamma64)+4*self.width*tiny
        low=exact-err;high=exact+err;out=[]
        for i,g in enumerate(exact.argmax(1).tolist()):
            other=high[i].clone();other[g]=-torch.inf
            gap=float(low[i,g]-other.max()) if len(other)>1 else None
            yes=int(self.counts[g])==1 and gap is not None and gap>0
            out.append(dict(certified=yes,winner=self.indices[g] if yes else None,group=g,margin=gap,execution_permitted=False))
        return out,exact,err
    def probability_bounds(self,records,exact,err):
        if exact.shape!=err.shape or exact.ndim!=2 or len(records)!=len(exact):raise ValueError("invalid folded bound receipt")
        logcounts=torch.log(self.counts.double());out=[]
        for i,r in enumerate(records):
            if not r["certified"]:out.append(None);continue
            g=r["group"];mask=torch.ones(len(self.counts),dtype=torch.bool);mask[g]=False
            lo,hi=exact[i]-err[i],exact[i]+err[i]
            lower=float(torch.sigmoid(lo[g]-torch.logsumexp(hi[mask]+logcounts[mask],0)))
            upper=float(torch.sigmoid(hi[g]-torch.logsumexp(lo[mask]+logcounts[mask],0)))
            out.append((max(0.,lower-1e-14),min(1.,upper+1e-14)))
        return out
    def tensor_bytes(self):
        return sum(t.numel()*t.element_size() for t in (self.columns,self.abs,self.counts))
