"""Research-only bounded FD covariance sketch + exact sparse cross statistics.

No full-feature-row history. Unshrunk label cross retains exact sums,
so covariance bounds do not automatically bound output behavior.
"""
from __future__ import annotations
import math
import torch
from .native_continual import TrainingCapture,feature_coordinates

class FDProjector:
    def __init__(self,width,vocab,rank,*,ridge=.001):
        if (type(width) is not int or type(rank) is not int or not 1<=rank<=width or len(vocab)<2 or len(set(vocab))!=len(vocab)
                or not math.isfinite(ridge) or ridge<=0):raise ValueError("invalid bounded FD configuration")
        self.width=width;self.ids=tuple(vocab);self.rank=rank;self.ridge=float(ridge)
        self.b=torch.empty(0,width,dtype=torch.float64);self.cross={};self.counts={};self.used=set()
        self.delta_sum=0.;self.shrinks=0;self.observations=0
    @torch.no_grad()
    def observe(self,x,target):
        if (x.shape!=(self.width,) or x.device.type!="cpu" or not x.is_floating_point() or not bool(torch.isfinite(x).all())
            or not bool(x.norm()>0) or target not in self.ids):raise ValueError("actual eventful row and registered target required")
        x=x.double()
        if len(self.b)==self.rank:
            _,sing,vh=torch.linalg.svd(self.b,full_matrices=False)
            sq=sing.square();delta=float(sq[-1]);shrunk=(sq-delta).clamp(min=0.)
            # Smallest singular direction exactly removed by construction.
            keep=shrunk>0
            self.b=shrunk[keep].sqrt()[:,None]*vh[keep]
            self.delta_sum+=delta;self.shrinks+=1
        self.b=torch.cat((self.b,x[None]),dim=0)
        if target not in self.cross:self.cross[target]=torch.zeros(self.width,dtype=torch.float64);self.counts[target]=0
        self.cross[target]+=x;self.counts[target]+=1;self.observations+=1
    @torch.no_grad()
    def advance(self,loop,captures):
        coords=feature_coordinates(loop)
        if tuple(loop.token_ids)!=self.ids:raise ValueError("coordinate vocabulary changed")
        for cap in captures:
            if type(cap) is not TrainingCapture or cap.vocabulary!=self.ids or cap.coordinates_sha256!=coords or cap.prefill_sha256 in self.used:
                raise ValueError("unbound or repeated actual receipt")
            for x,y in zip(cap.features,cap.targets.tolist()):self.observe(x,y)
            self.used.add(cap.prefill_sha256)
    @torch.no_grad()
    def solve(self,*,project_cross=False):
        if not self.observations or type(project_cross) is not bool:raise ValueError("invalid bounded solve")
        _,s,vh=torch.linalg.svd(self.b,full_matrices=False);q=vh.T
        active=sorted(self.cross);raw=torch.stack([self.cross[t] for t in active],dim=1);mean=raw.sum(1,keepdim=True)/len(self.ids)
        def apply(c):
            z=q.T@c;span=q@(z/(s.square()+self.ridge)[:,None])
            if not project_cross:span+=(c-q@z)/self.ridge
            return span
        absent=apply(-mean);w=absent.expand(self.width,len(self.ids)).clone();w[:,[self.ids.index(t) for t in active]]=apply(raw-mean)
        if not bool(torch.isfinite(w).all()):raise ValueError("nonfinite bounded fit")
        return w
    def report(self):
        return dict(rank_cap=self.rank,retained_rows=len(self.b),shrinks=self.shrinks,delta_sum=self.delta_sum,active_columns=len(self.cross),
            tensor_bytes=8*(self.b.numel()+sum(x.numel() for x in self.cross.values())+len(self.counts)),
            dense_stats_bytes=8*(self.width*self.width+self.width*len(self.ids)+len(self.ids)))
