"""Research candidate: observable clause-boundary scope for input role localization.

Delimiter fingerprints supplied from A-only clause calibration, not hidden
episode IDs or target labels. The guard selects a role location in one
eligible observed segment; multiple eligible segments remain ambiguous.
No output routing or claim of automatic segmentation without a cue.
"""
from __future__ import annotations
from .native_contextual_role import _fingerprints
from .native_role_context_guard import guarded_crossform

def locate_scoped_role(vectors,model,guard,boundaries,*,intent_guard=None):
    if not isinstance(boundaries,(tuple,list,set)) or not boundaries or len(boundaries)>16:
        raise ValueError("bounded observed delimiter inventory required")
    if any(type(x) is not str or len(x)!=64 for x in boundaries):
        raise ValueError("invalid sensory delimiter fingerprint")
    tokens=_fingerprints(vectors)
    segments=[];start=0
    for i,t in enumerate(tokens):
        if t in boundaries:
            if i+1>start:segments.append((start,i+1))
            start=i+1
    if start<len(tokens):segments.append((start,len(tokens)))
    eligible=[];receipts=[]
    for start,stop in segments:
        if stop-start<3:
            receipts.append(dict(start=start,stop=stop,status="short_scope"));continue
        if intent_guard is not None:
            from .native_scope_intent_guard import intent_admitted
            admitted,intent_receipt=intent_admitted(vectors[start:stop],intent_guard)
            if not admitted:
                receipts.append(dict(start=start,stop=stop,status="intent_declined",intent=intent_receipt));continue
        pos,r=guarded_crossform(vectors[start:stop],model,guard)
        receipts.append(dict(start=start,stop=stop,local_position=pos,receipt=r,status=r["status"]))
        if pos is not None:eligible.append(start+pos)
    internal_ambiguity=any(r["status"]=="ambiguous" for r in receipts)
    if internal_ambiguity or len(eligible)>1:
        return None,dict(status="ambiguous",positions=eligible,segments=receipts)
    if not eligible:return None,dict(status="missing",positions=[],segments=receipts)
    return eligible[0],dict(status="unique",observed_position=eligible[0],positions=eligible,segments=receipts)
