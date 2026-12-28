"""Research-only revision of exact archived native rate+latency ridge statistics."""
from __future__ import annotations
import torch
from ziwago.organism.trainer_handoff import data_sha256
class LatentStatsRevision:
    def __init__(self,archive,sources,labels,classes):
        if len(sources)!=archive.shape[0] or len(set(sources))!=len(sources) or len(labels)!=len(sources) or any(type(i) is not int or not 0<=i<classes for i in labels):raise ValueError("invalid source inventory")
        self.archive=archive;self.sources=tuple(sources);self.labels=tuple(labels);self.classes=classes;self.binding=archive.archive_sha256
        d=archive.shape[1]*2+1;self.g=torch.zeros(d,d,dtype=torch.float64);self.h=torch.zeros(d,classes,dtype=torch.float64);self.active={};self.used=set()
    def sha256(self):
        return data_sha256(dict(binding=self.binding,g=self.g,h=self.h,active=self.active,used=tuple(sorted(self.used))))
    def receipt(self,i):
        if type(i) is not int or not 0<=i<len(self.sources):raise ValueError("invalid source row")
        return data_sha256((self.binding,i,self.sources[i],self.labels[i]))
    def _row(self,i):
        if self.archive.archive_sha256!=self.binding:raise ValueError("stale archive")
        c,l=self.archive.restore_slice(i,i+1);x=torch.cat((c,l,torch.ones(1,1)),1).double()[0];y=torch.nn.functional.one_hot(torch.tensor(self.labels[i]),self.classes).double()
        return x,y
    @torch.no_grad()
    def revise(self,add=(),retract=(),*,expected_sha256):
        if expected_sha256!=self.sha256() or not (add or retract):raise ValueError("stale or empty revision")
        g=self.g.clone();h=self.h.clone();active=self.active.copy();used=self.used.copy()
        for i,r in retract:
            if active.get(i)!=r or self.receipt(i)!=r:raise ValueError("unbound original source")
            x,y=self._row(i);g-=torch.outer(x,x);h-=torch.outer(x,y);del active[i]
        for i,r in add:
            if i in active or r in used or self.receipt(i)!=r:raise ValueError("duplicate or unbound source")
            x,y=self._row(i);g+=torch.outer(x,x);h+=torch.outer(x,y);active[i]=r;used.add(r)
        if not active:raise ValueError("empty active readout")
        # G is PSD by construction; reject corruption (not clip it).
        eig=torch.linalg.eigvalsh((g+g.T)*.5)
        if float(eig.min()) < -1e-8*max(1.,float(eig.abs().max())):raise ValueError("invalid revised Gram")
        self.g,self.h,self.active,self.used=g,h,active,used
        return self.solve()
    def solve(self,ridge=.1):
        return torch.linalg.solve(self.g+ridge*torch.eye(len(self.g),dtype=torch.float64),self.h).float()
