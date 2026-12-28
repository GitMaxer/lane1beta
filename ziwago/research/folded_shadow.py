"""Authenticated ledger-bound shadow-only strict winner and fallthrough receipt."""
from __future__ import annotations
import torch
from .weighted_teacher_ledger import WeightedTeacherLedger
from .folded_rank_certificate import FoldedRankCertificate,digest

class FoldedShadowPlan:
    def __init__(self,ledger,*,fast_owner_guard=False):
        if type(ledger) is not WeightedTeacherLedger:raise ValueError("native teacher ledger required")
        self.ledger_sha=ledger.sha256();self.folded=ledger.solve()
        self.certificate=FoldedRankCertificate(self.folded,digest(self.folded))
        if ledger.sha256()!=self.ledger_sha:raise ValueError("ledger changed at compile")
        self.guard=None
        if fast_owner_guard:
            from .folded_shadow_guard import FoldedShadowGuard
            self.guard=FoldedShadowGuard(ledger,self.folded,self.certificate,self.ledger_sha)
    def current(self,ledger):
        if self.guard is not None:
            result=self.guard.current(ledger,self.folded,self.certificate)
            if result is not None:return result
        return type(ledger) is WeightedTeacherLedger and ledger.sha256()==self.ledger_sha and self.certificate.current(self.folded)
    @torch.no_grad()
    def observe(self,ledger,x,native_token_ids):
        """Never supplies native logits. Uncertified falls through to observed raw receipt."""
        if not self.current(ledger):raise ValueError("stale folded shadow owner")
        if x.ndim!=2 or len(x)!=len(native_token_ids) or any(type(t) is not int or t not in ledger.vocab for t in native_token_ids):
            raise ValueError("missing observed raw token receipt")
        records,z,e=self.certificate.certify(x);p=self.certificate.probability_bounds(records,z,e)
        out=[]
        for r,token,prob in zip(records,native_token_ids,p,strict=True):
            target=self.folded.vocab[r["winner"]] if r["certified"] else None
            if target is not None and target!=token:raise RuntimeError("actual raw winner disagrees with certificate")
            out.append(dict(native_token=token,certified_token=target,certified=r["certified"],fallback=not r["certified"],probability_bounds=prob,margin=r["margin"],execution_permitted=False))
        if not self.current(ledger):raise ValueError("folded ledger changed during shadow receipt")
        return out
