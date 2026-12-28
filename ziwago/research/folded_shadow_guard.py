"""Research-only exclusive immutable owner identity/version guard.

Full hash at creation. Fast checks require ordinary torch version counters,
same immutable metadata and exact tensor identities. Equal-valued replacement
is refused. No concurrent/raw-storage/ABA protection; unsupported versions use
full current hash in FoldedShadowPlan. No native execution permit.
"""
from __future__ import annotations
from .weighted_teacher_ledger import WeightedTeacherLedger
from .folded_rank_certificate import digest
from ziwago.organism.trainer_handoff import data_sha256

def token(t):
    try:return (id(t),t._version)
    except RuntimeError:return None

class FoldedShadowGuard:
    def __init__(self,ledger,folded,certificate,ledger_sha):
        if type(ledger) is not WeightedTeacherLedger or ledger.sha256()!=ledger_sha or not certificate.current(folded):
            raise ValueError("unbound source guard")
        self.vocab=ledger.vocab;self.coordinates=ledger.coordinates;self.ridge=ledger.ridge;self.width=ledger.width;self.max_rows=ledger.max_rows;self.used=frozenset(ledger.used)
        self.rows=tuple((key,h,(x,y,w),tuple(token(z) for z in (x,y,w))) for key,(h,x,y,w) in ledger.active.items())
        self.certificate=certificate;self.certificate_meta=(certificate.snapshot_sha,certificate.folded_sha256,certificate.source_sha256,certificate.vocab_length,certificate.width,certificate.gamma,certificate.gamma64)
        self.folded=folded;self.folded_tokens=tuple(token(z) for z in (folded.support,folded.values,folded.common))
        self.fast=all(x is not None for _,_,_,ts in self.rows for x in ts) and all(t is not None for t in self.folded_tokens)
    def current(self,ledger,folded,certificate):
        if not self.fast:return None
        if (type(ledger) is not WeightedTeacherLedger or ledger.vocab is not self.vocab or ledger.coordinates!=self.coordinates or ledger.ridge!=self.ridge
            or ledger.width!=self.width or ledger.max_rows!=self.max_rows or frozenset(ledger.used)!=self.used or folded is not self.folded
            or len(ledger.active)!=len(self.rows) or tuple(token(z) for z in (folded.support,folded.values,folded.common))!=self.folded_tokens):
            return False
        for (key,h,tensors,ts),(k,(hh,x,y,w)) in zip(self.rows,ledger.active.items(),strict=True):
            if key!=k or h!=hh or any(a is not b for a,b in zip(tensors,(x,y,w))) or tuple(token(z) for z in (x,y,w))!=ts:return False
        return certificate is self.certificate and self.certificate_meta==(certificate.snapshot_sha,certificate.folded_sha256,certificate.source_sha256,certificate.vocab_length,certificate.width,certificate.gamma,certificate.gamma64) and certificate.snapshot_sha==data_sha256((certificate.columns,certificate.abs,certificate.counts,certificate.indices))
