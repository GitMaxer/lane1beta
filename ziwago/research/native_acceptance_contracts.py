"""Research-only admission and diagnostics for legacy native fixture boundaries.

These checks do not modify native defaults or backfill persisted checkpoints.
"""
from __future__ import annotations
import inspect
def explicit_keyword_contract(callable_,names):
    """Report required explicit native keyword parameters, no speculative kwargs."""
    if not callable(callable_) or not names or any(type(n) is not str or not n for n in names):raise ValueError("invalid native keyword contract")
    sig=inspect.signature(callable_);missing=[]
    for n in names:
        p=sig.parameters.get(n)
        if p is None or p.kind not in (p.POSITIONAL_OR_KEYWORD,p.KEYWORD_ONLY):missing.append(n)
    return dict(explicit_supported=not missing,missing=tuple(missing),signature=str(sig),execution_permitted=False)
def require_vote_ancestry_contract(owner_or_class):
    method=getattr(owner_or_class,"_episodic_language_votes",None)
    r=explicit_keyword_contract(method,("capture_vote_ancestry",)) if callable(method) else dict(explicit_supported=False,missing=("capture_vote_ancestry",),signature=None,execution_permitted=False)
    if not r["explicit_supported"]:raise ValueError("native source vote ancestry API unavailable; matched source gate must not execute")
    return r
