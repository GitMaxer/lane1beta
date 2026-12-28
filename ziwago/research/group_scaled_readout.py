"""Research-only train-fitted relative resource/rate scaling."""
from __future__ import annotations
import torch
class GroupReadout:
    def __init__(self,x,y,split,relative,normalize=True,regularization=.1):
        if x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or not 0<split<x.shape[1] or relative<0 or regularization<=0 or not torch.isfinite(x).all() or not torch.isfinite(y).all():raise ValueError("invalid group ridge inputs")
        self.split=split;self.relative=float(relative);self.normalize=normalize
        self.mean=x.mean(0) if normalize else torch.zeros_like(x[0]);z=x-self.mean
        self.scale=torch.ones_like(self.mean)
        if normalize:
            for sl in (slice(0,split),slice(split,None)):
                self.scale[sl]=z[:,sl].square().sum(1).mean().sqrt().clamp_min(1e-6)
        self.factor=torch.ones_like(self.mean);self.factor[:split]=relative
        a=self.transform(x)
        a=torch.cat((a,torch.ones(len(a),1)),dim=1).double()
        self.w=torch.linalg.solve(a.T@a+regularization*torch.eye(a.shape[1],dtype=torch.float64),a.T@y.double()).float()
    def transform(self,x):
        if x.ndim!=2 or x.shape[1]!=len(self.mean) or not torch.isfinite(x).all():raise ValueError("invalid cue")
        return (x-self.mean)/self.scale*self.factor
    def predict(self,x):
        a=self.transform(x);return torch.cat((a,torch.ones(len(a),1)),dim=1)@self.w
