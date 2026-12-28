"""Research-only compact residual adapter, fitted only on actual episode rows."""
from __future__ import annotations
from collections import Counter
import torch
from ziwago.organism.trainer_handoff import data_sha256

class EpisodicRankAdapter:
    def __init__(self,base,x,targets,vocab,ridge=.001):
        if base.ndim!=2 or x.ndim!=2 or len(x)==0 or x.shape[1]!=base.shape[0] or targets.shape!=(len(x),) or len(vocab)!=base.shape[1] or len(set(vocab))!=len(vocab) or ridge<=0 or not torch.isfinite(base).all() or not torch.isfinite(x).all():
            raise ValueError("invalid observed adaptation")
        cols={t:i for i,t in enumerate(vocab)};idx=torch.tensor([cols[int(t)] for t in targets]);z=x.double();b=base.double()
        y=torch.full((len(z),len(vocab)),-1./len(vocab),dtype=torch.float64);y[torch.arange(len(z)),idx]+=1.
        self.left=z.T.float();self.right=torch.linalg.solve(z@z.T+ridge*torch.eye(len(z),dtype=torch.float64),y-z@b).float()
        self.rank=min(len(z),int(torch.linalg.matrix_rank(z)));self.shape=tuple(base.shape);self.base_sha256=data_sha256(base)
    def materialize(self,base):
        if tuple(base.shape)!=self.shape or data_sha256(base)!=self.base_sha256:raise ValueError("base binding mismatch")
        return (base.double()+self.left.double()@self.right.double()).to(base.dtype)
    def report(self):
        return dict(rank=self.rank,factor_bytes=(self.left.numel()+self.right.numel())*4,dense_delta_bytes=self.shape[0]*self.shape[1]*4)
class SourceAddressGate:
    def __init__(self,source_tokens,actual_q):
        if actual_q.ndim!=2 or len(source_tokens)!=len(actual_q) or len(actual_q)<2 or not torch.isfinite(actual_q).all():raise ValueError("invalid source bank")
        src=[set(s) for s in source_tokens];c=Counter(t for s in src for t in s);self.rare=[{t for t in s if c[t]==1} for s in src];self.all_rare=set().union(*self.rare)
        self.mean=actual_q.mean(0);z=actual_q-self.mean
        if bool((z.norm(dim=1)<=1e-6).any()):raise ValueError("degenerate native query bank")
        self.z=torch.nn.functional.normalize(z,dim=1)
    def select(self,tokens,q):
        r=set(tokens)&self.all_rare
        candidates=[i for i,s in enumerate(self.rare) if len(s)>=1 and r==s]
        x=q-self.mean
        if x.norm()<=1e-6:return dict(identity=None,lexical=candidates,top=None,score=None,margin=None)
        v=self.z@torch.nn.functional.normalize(x,dim=0);score,idx=v.sort(descending=True);top=int(idx[0]);margin=float(score[0]-score[1])
        yes=candidates==[top] and float(score[0])>=.85 and margin>=.05
        return dict(identity=top if yes else None,lexical=candidates,top=top,score=float(score[0]),margin=margin)
