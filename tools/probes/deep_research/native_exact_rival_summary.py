"""Research V642: exact compressed rival summary for a fixed write inventory.

A full vocabulary scan is mandatory once per fixed score snapshot and touched
column set. Unchanged rivals share a zero delta; their maximum is sufficient
for every candidate preview. No approximate top-k, no inference hooks.
"""
from __future__ import annotations
import torch

class ExactRivalSummary:
    @torch.no_grad()
    def __init__(self,guard,columns,*,block=2048):
        cols=tuple(sorted(columns))
        if not cols or len(set(cols))!=len(cols) or any(type(c) is not int or not 0<=c<guard.shape[1] for c in cols):
            raise ValueError("invalid touched columns")
        if type(block) is not int or block<1:
            raise ValueError("invalid block size")
        self.guard=guard
        self.scores=guard.scores
        self.version=self.scores._version
        self.columns=cols
        self.pins=tuple((v,v._version) for v in (guard.y,guard.row,guard.cont,guard.content_floor,guard.role_floor))
        self.eos=guard.eos
        s=self.scores
        self.maximum=torch.full_like(s[:,0],-torch.inf)
        for start in range(0,s.shape[1],block):
            end=min(start+block,s.shape[1])
            v=s[:,start:end].clone()
            removed=[c-start for c in cols if start<=c<end]
            if start<=guard.eos<end:removed.append(guard.eos-start)
            if removed:v[:,removed]=-torch.inf
            inside=(guard.y>=start)&(guard.y<end)
            v[guard.row[inside],guard.y[inside]-start]=-torch.inf
            self.maximum=torch.maximum(self.maximum,v.max(dim=1).values)
        self.target=s[guard.row,guard.y].clone()
        self.stop=s[:,guard.eos].clone()
        self.touched=s[:,list(cols)].clone()
    def _check(self):
        g=self.guard
        if (g.scores is not self.scores or g.scores._version!=self.version or g.eos!=self.eos or
            any(v is not old or v._version!=version for v,(old,version) in zip((g.y,g.row,g.cont,g.content_floor,g.role_floor),self.pins,strict=True))):
            raise RuntimeError("stale exact rival summary")
    @torch.no_grad()
    def margin_scale(self,ds):
        self._check();g=self.guard;cols=self.columns
        if ds.shape!=self.touched.shape or not bool(torch.isfinite(ds).all()):raise ValueError("invalid score displacement")
        td=torch.zeros_like(self.target)
        for j,c in enumerate(cols):td[g.y==c]=ds[g.y==c,j]
        scale=1.
        for j,c in enumerate(cols):
            floor=torch.where(g.cont & (c!=g.eos),g.content_floor,g.role_floor)
            scale=min(scale,g._limit(self.target-self.touched[:,j]-floor,td-ds[:,j],g.y!=c))
        floor=torch.where(g.cont,g.content_floor,g.role_floor)
        scale=min(scale,g._limit(self.target-self.maximum-floor,td,torch.isfinite(self.maximum)))
        if g.eos not in cols:scale=min(scale,g._limit(self.target-self.stop-g.role_floor,td,g.cont))
        return scale
    @torch.no_grad()
    def rounded_shortfalls(self,replacement):
        self._check();g=self.guard
        if replacement.shape!=self.touched.shape or not bool(torch.isfinite(replacement).all()):raise ValueError("invalid rounded replacement")
        target=self.target.clone();stop=self.stop.clone();maximum=self.maximum.clone()
        for j,c in enumerate(self.columns):
            v=replacement[:,j]
            match=g.y==c
            target[match]=v[match]
            if c==g.eos:stop=v
            else:maximum=torch.maximum(maximum,torch.where(match,-torch.inf,v))
        gap=target-maximum
        content=torch.where(g.cont,gap,torch.zeros_like(gap))
        role=torch.where(g.cont,target-stop,gap)
        c=float((g.content_floor[g.cont]-content[g.cont]).clamp_min(0).max()) if bool(g.cont.any()) else 0.
        r=float((g.role_floor-role).clamp_min(0).max())
        return c,r
