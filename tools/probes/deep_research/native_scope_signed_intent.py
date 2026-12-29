"""Research V638: tri-state input-only scope intent, preserving ambiguity.

Negative evidence and unsupported prefixes are different. An unresolved
positive/unknown candidate must not disappear just because another clause
can be localized. Only a separately learned negative intent excludes a
scope before role disambiguation. No response choice or forced refusal.
"""
from __future__ import annotations
from dataclasses import dataclass
from .native_scope_intent_guard import fit_scope_intent,intent_admitted
from .native_contextual_role import _fingerprints
from .native_role_context_guard import guarded_crossform

@dataclass(frozen=True)
class SignedScopeIntent:
    positive:object
    negative:object

def fit_signed_scope_intent(positive_forms,negative_forms,**kwargs):
    positive=fit_scope_intent(positive_forms,[v for f in negative_forms for v in f],**kwargs)
    negative=fit_scope_intent(negative_forms,[v for f in positive_forms for v in f],**kwargs)
    return SignedScopeIntent(positive,negative)

def classify_intent(vectors,model):
    if type(model) is not SignedScopeIntent:raise ValueError("invalid signed intent")
    p,pr=intent_admitted(vectors,model.positive);n,nr=intent_admitted(vectors,model.negative)
    status="positive" if p and not n else "negative" if n and not p else "unknown"
    return status,dict(positive=pr["prefix_matches"],negative=nr["prefix_matches"])

def locate_signed_scope(vectors,role,context,boundaries,intent):
    if not boundaries:raise ValueError("observed boundaries required")
    tokens=_fingerprints(vectors);segments=[];start=0
    for i,t in enumerate(tokens):
        if t in boundaries:
            if i+1>start:segments.append((start,i+1))
            start=i+1
    if start<len(tokens):segments.append((start,len(tokens)))
    eligible=[];unresolved=[];receipts=[]
    for a,b in segments:
        if b-a<3:
            receipts.append(dict(start=a,stop=b,status="short_scope"));continue
        pos,r=guarded_crossform(vectors[a:b],role,context)
        status,ir=classify_intent(vectors[a:b],intent)
        row=dict(start=a,stop=b,intent=status,intent_receipt=ir,role_receipt=r,local_position=pos)
        receipts.append(row)
        if status=="negative":continue
        if status=="positive" and pos is not None:eligible.append(a+pos);continue
        # A marker-bracketed unknown or missing/ambiguous role can be an
        # alternative live query. Do not silently drop it.
        if pos is not None or r["status"] in ("missing","ambiguous") and r.get("marker_matches",0)>0:
            unresolved.append(dict(start=a,stop=b,position=None if pos is None else a+pos))
    if len(eligible)==1 and not unresolved:
        return eligible[0],dict(status="unique",observed_position=eligible[0],eligible=eligible,unresolved=unresolved,segments=receipts)
    return None,dict(status="ambiguous" if len(eligible)>1 or (eligible and unresolved) else "unresolved" if unresolved else "missing",
                     eligible=eligible,unresolved=unresolved,segments=receipts)
