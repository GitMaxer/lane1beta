"""Research-only conservative FP32 full-vocabulary rank certificate.

This certifies a strict winner under standard IEEE FP32 CPU dot-product
rounding bounds, not raw logits, probabilities, training, or runtime release.
"""
from __future__ import annotations
import torch
from ziwago.organism.trainer_handoff import data_sha256
from .projector_column_compute import compile_columns

class RankCertificate:
    def __init__(self,w,expected_sha256):
        if w.dtype!=torch.float32 or w.device.type!="cpu" or w.ndim!=2:raise ValueError("unsupported certificate W")
        c=compile_columns(w,expected_sha256=expected_sha256);self.unique=c.unique.double();self.abs=self.unique.abs();self.index=c.index;self.weight_sha256=expected_sha256
        self.counts=torch.bincount(self.index,minlength=self.unique.shape[1]);self.first=torch.full((len(self.counts),),len(self.index),dtype=torch.int64)
        self.first.scatter_reduce_(0,self.index,torch.arange(len(self.index)),reduce="amin",include_self=True)
        self.width=w.shape[0];self.u=2.**-24;self.u64=2.**-53
        if 2*self.width*self.u>=.5 or bool(((self.abs>0)&(self.abs<torch.finfo(torch.float32).tiny)).any()):raise ValueError("unsupported width/subnormal source")
        self.gamma=(2*self.width*self.u)/(1-2*self.width*self.u)
        self.gamma64=(2*self.width*self.u64)/(1-2*self.width*self.u64)
        self.snapshot_sha=data_sha256((self.unique,self.index,self.counts,self.first))
    def current(self,w):return w.dtype==torch.float32 and w.device.type=="cpu" and data_sha256(w)==self.weight_sha256 and data_sha256((self.unique,self.index,self.counts,self.first))==self.snapshot_sha
    @torch.no_grad()
    def certify(self,x):
        if x.ndim not in (1,2) or x.shape[-1]!=self.width or x.dtype!=torch.float32 or x.device.type!="cpu" or torch.get_float32_matmul_precision()!="highest" or not bool(torch.isfinite(x).all()):
            raise ValueError("unsupported observed CPU feature")
        a=x.double().reshape(-1,self.width);absx=a.abs();tiny=torch.finfo(torch.float32).tiny
        if bool(((absx>0)&(absx<tiny)).any()) or float(absx.max()*self.abs.max())*self.width>torch.finfo(torch.float32).max/2:raise ValueError("subnormal/overflow outside bound")
        exact=a@self.unique;sumabs=absx@self.abs
        # FP64 helper summation bound plus FP32 products/accumulation;
        # absolute normal threshold cushion for possible underflow/FTZ.
        err=(self.gamma+self.gamma64*(1+self.gamma))*sumabs/(1-self.gamma64)+4*self.width*tiny
        low=exact-err;high=exact+err
        groups=exact.argmax(1);out=[]
        for i,g in enumerate(groups.tolist()):
            other=high[i].clone();other[g]=-torch.inf
            gap=float(low[i,g]-other.max()) if len(other)>1 else float("inf")
            unique_winner=int(self.counts[g])==1
            out.append(dict(certified=unique_winner and gap>0,winner=int(self.first[g]) if unique_winner and gap>0 else None,group=g,group_count=int(self.counts[g]),margin=gap if len(other)>1 else None,max_bound=float(err[i].max()),execution_permitted=False))
        return out,exact,err

    @torch.no_grad()
    def probability_bounds(self,records,exact,err):
        """Real softmax probability interval for each certified strict winner.
        Full vocabulary multiplicities included, no raw score reconstruction.
        This does not certify implementation-specific FP32 softmax rounding.
        """
        if exact.shape!=err.shape or exact.ndim!=2 or len(records)!=len(exact):raise ValueError("invalid rank certificate probability receipt")
        logcounts=torch.log(self.counts.double());out=[]
        for i,r in enumerate(records):
            if not r["certified"]:out.append(None);continue
            g=r["group"];mask=torch.ones(len(self.counts),dtype=torch.bool);mask[g]=False
            lo,hi=exact[i]-err[i],exact[i]+err[i]
            other_hi=torch.logsumexp(hi[mask]+logcounts[mask],0);other_lo=torch.logsumexp(lo[mask]+logcounts[mask],0)
            lower=float(torch.sigmoid(lo[g]-other_hi));upper=float(torch.sigmoid(hi[g]-other_lo))
            # FP64 helper rounding cushion; never assert FP32 probability bit parity.
            out.append((max(0.,lower-1e-14),min(1.,upper+1e-14)))
        return out
