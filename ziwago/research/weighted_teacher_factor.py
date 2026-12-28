"""Research-only append-block Cholesky cache for authenticated weighted teacher rows.

Original rows remain the authority. Any retraction or reordered/modified prefix
rebuilds the exact dense dual Gram. No truncated state, raw score substitution
or native executor integration.
"""
from __future__ import annotations
import torch
from .weighted_teacher_ledger import WeightedTeacherLedger,FoldedWeightedProjector
from ziwago.organism.trainer_handoff import data_sha256

class WeightedTeacherFactor:
    def __init__(self):
        self.ledger_sha=None
        self.cache_sha=None
        self.entries=()
        self.coordinates=None
        self.vocab=None
        self.ridge=None
        self.a=self.y=self.scale=self.factor=None
    def _inventory(self,l):
        if type(l) is not WeightedTeacherLedger or not l.active:raise ValueError("nonempty authenticated teacher ledger required")
        return tuple((key,data_sha256((digest,x,y,w)),len(x)) for key,(digest,x,y,w) in l.active.items())
    @torch.no_grad()
    def update(self,ledger,*,expected_previous_sha):
        if self.ledger_sha!=expected_previous_sha:raise ValueError("stale factor receipt")
        if self.ledger_sha is not None and self.cache_sha!=data_sha256((self.a,self.y,self.scale,self.factor,self.entries,self.ledger_sha)):
            raise ValueError("cached factor mutated")
        if type(ledger) is not WeightedTeacherLedger:raise ValueError("native teacher ledger required")
        sha=ledger.sha256();inv=self._inventory(ledger)
        x=torch.cat([v[1] for v in ledger.active.values()]);y=torch.cat([v[2] for v in ledger.active.values()]);scale=torch.cat([v[3] for v in ledger.active.values()]).sqrt();a=x.double()*scale[:,None]
        compatible=self.coordinates==ledger.coordinates and self.vocab==ledger.vocab and self.ridge==ledger.ridge
        prefix=compatible and bool(self.entries) and inv[:len(self.entries)]==self.entries and len(inv)>len(self.entries)
        reason="rebuild"
        if prefix:
            n=len(self.a)
            if not torch.equal(a[:n],self.a):raise ValueError("original observed row prefix changed")
            b=a[n:];c=b@self.a.T
            lower=torch.linalg.solve_triangular(self.factor,c.T,upper=False).T
            schur=b@b.T;schur.diagonal().add_(ledger.ridge);schur-=lower@lower.T
            f,info=torch.linalg.cholesky_ex(schur)
            if int(info)==0 and bool(torch.isfinite(f).all()):
                factor=torch.zeros(len(a),len(a),dtype=torch.float64);factor[:n,:n]=self.factor;factor[n:,:n]=lower;factor[n:,n:]=f
                # Check extension block and cross, without rebuilding full old Gram.
                rel=max(float((lower@self.factor.T-c).abs().max()),float((f@f.T-schur).abs().max()))/max(1.,float(c.abs().max()),float(schur.abs().max()))
                if rel<=1e-10:reason="append_block"
        if reason=="rebuild":
            k=a@a.T;k.diagonal().add_(ledger.ridge);factor=torch.linalg.cholesky(k)
        label=torch.tensor([ledger.vocab.index(t) for t in y.tolist()],dtype=torch.int64);support=torch.unique(label,sorted=True)
        rhs=(-scale[:,None]/len(ledger.vocab)).expand(-1,len(support)).clone()
        positions=torch.searchsorted(support,label);rhs[torch.arange(len(label)),positions]+=scale
        values=(a.T@torch.cholesky_solve(rhs,factor)).to(x.dtype);common=(a.T@torch.cholesky_solve((-scale/len(ledger.vocab))[:,None],factor))[:,0].to(x.dtype)
        if not bool(torch.isfinite(values).all() and torch.isfinite(common).all()) or ledger.sha256()!=sha:raise ValueError("source changed or nonfinite factor solution")
        folded=FoldedWeightedProjector(ledger.vocab,support,values,common,data_sha256(tuple((key,v[0]) for key,v in ledger.active.items())))
        self.ledger_sha=sha;self.entries=inv;self.coordinates=ledger.coordinates;self.vocab=ledger.vocab;self.ridge=ledger.ridge
        self.a=a;self.y=y;self.scale=scale;self.factor=factor
        self.cache_sha=data_sha256((self.a,self.y,self.scale,self.factor,self.entries,self.ledger_sha))
        return folded,dict(method=reason,rows=len(a),factor_bytes=factor.numel()*factor.element_size(),cached_tensor_bytes=sum(z.numel()*z.element_size() for z in (a,y,scale,factor)),execution_permitted=False)
