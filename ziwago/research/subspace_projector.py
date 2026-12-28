"""Research-only streaming feature basis and sparse support ridge statistics."""
from __future__ import annotations
import math
import torch
from .native_continual import TrainingCapture,feature_coordinates

class SubspaceProjector:
    def __init__(self,width,vocab,*,ridge=.001,tol=1e-10):
        if (type(width) is not int or width<1 or len(vocab)<2 or len(set(vocab))!=len(vocab)
                or not math.isfinite(ridge) or ridge<=0 or not math.isfinite(tol) or not 0<tol<1):
            raise ValueError("invalid subspace projector")
        self.ids=tuple(vocab);self.width=width;self.ridge=ridge;self.tol=tol
        self.q=torch.empty(width,0,dtype=torch.float64);self.gram=torch.empty(0,0,dtype=torch.float64)
        self.cross={};self.counts={};self.used=set();self.observations=0;self.discarded_max=0.;self.discarded_sq=0.
    @torch.no_grad()
    def observe(self,x,token):
        if (x.shape!=(self.width,) or x.device.type!="cpu" or not x.is_floating_point()
            or not bool(torch.isfinite(x).all()) or not bool(x.norm()>0) or token not in self.ids):
            raise ValueError("eventful native feature and registered target required")
        x=x.double();p=self.q.T@x;r=x-self.q@p
        # Reorthogonalize once; retain exact span except explicit tolerance.
        corr=self.q.T@r;p+=corr;r-=self.q@corr
        norm=float(r.norm());rank=self.q.shape[1]
        if norm>self.tol*max(1.,float(x.norm())):
            if rank>=self.width:raise RuntimeError("full basis residual exceeds tolerance")
            self.q=torch.cat((self.q,(r/norm)[:,None]),dim=1)
            g=torch.zeros(rank+1,rank+1,dtype=torch.float64);g[:rank,:rank]=self.gram;self.gram=g
            self.cross={t:torch.cat((v,torch.zeros(1,dtype=torch.float64))) for t,v in self.cross.items()}
            p=torch.cat((p,torch.tensor([norm],dtype=torch.float64)))
        else:
            self.discarded_max=max(self.discarded_max,norm);self.discarded_sq+=norm*norm
        self.gram+=torch.outer(p,p)
        if token not in self.cross:self.cross[token]=torch.zeros(len(p),dtype=torch.float64);self.counts[token]=0
        self.cross[token]+=p;self.counts[token]+=1;self.observations+=1
    @torch.no_grad()
    def advance(self,loop,captures):
        coords=feature_coordinates(loop)
        if tuple(loop.token_ids)!=self.ids:raise ValueError("coordinate vocabulary changed")
        for cap in captures:
            if type(cap) is not TrainingCapture or cap.vocabulary!=self.ids or cap.coordinates_sha256!=coords or cap.prefill_sha256 in self.used:
                raise ValueError("unbound or repeated actual receipt")
            for x,y in zip(cap.features,cap.targets.tolist()):self.observe(x,y)
            self.used.add(cap.prefill_sha256)
        return self.solve().to(loop.w_projector)
    @torch.no_grad()
    def solve(self):
        if not self.observations:raise ValueError("no eventful rows")
        r=self.q.shape[1];g=self.gram+self.ridge*torch.eye(r,dtype=torch.float64)
        chol=torch.linalg.cholesky(g)
        active=sorted(self.cross);rhs=torch.stack([self.cross[t] for t in active],dim=1)
        mean=rhs.sum(1,keepdim=True)/len(self.ids)
        # One shared absent solution, identical full vocabulary centering.
        absent=self.q@torch.cholesky_solve(-mean,chol)
        w=absent.expand(self.width,len(self.ids)).clone()
        columns=[self.ids.index(t) for t in active]
        w[:,columns]=self.q@torch.cholesky_solve(rhs-mean,chol)
        if not bool(torch.isfinite(w).all()):raise ValueError("nonfinite subspace fit")
        return w
    def tensor_bytes(self):
        # Counts as int64 per active token. Python receipt metadata not included.
        return (self.q.numel()+self.gram.numel()+sum(x.numel() for x in self.cross.values())+len(self.counts))*8
    def report(self):
        rank=self.q.shape[1]
        return dict(rank=rank,active_columns=len(self.cross),tensor_bytes=self.tensor_bytes(),
                    dense_stats_bytes=8*(self.width*self.width+self.width*len(self.ids)+len(self.ids)),
                    compact_support_stats_bytes=8*(self.width*self.width+self.width*len(self.cross)+2*len(self.cross)),
                    discarded_max=self.discarded_max,discarded_sq=self.discarded_sq,
                    orthogonality_error=float((self.q.T@self.q-torch.eye(rank,dtype=torch.float64)).abs().max()))
