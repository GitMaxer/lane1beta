"""Research candidate: causal observable-cue link layer, not a stream parser.

Each event exposes a sensory noun/colour/cue fingerprint and an observed
kind supplied by an upstream segmentation mechanism. The matcher never
receives latent episode IDs or target links. Bounded past-only pending
inventory; unique visible cue or explicit unresolved/no write. This
isolates source lineage independently of sign correctness.
"""
from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class VisibleEvent:
    kind:str
    noun:str
    colour:str
    cue:str|None

def match_links(events,*,mode="cue_guard",window=8,capacity=8):
    if mode not in ("window","cue_guard") or type(window) is not int or type(capacity) is not int or not 1<=window<=64 or not 1<=capacity<=64:
        raise ValueError("invalid bounded causal link policy")
    pending=[];links=[];receipts=[];expired=0;evicted=0
    for i,e in enumerate(events):
        if type(e) is not VisibleEvent or e.kind not in ("description","fact") or not e.noun or not e.colour:
            raise ValueError("invalid observed event layer")
        before=len(pending);pending=[(j,v) for j,v in pending if i-j<=window];expired+=before-len(pending)
        matches=[(j,v) for j,v in pending if v.kind!=e.kind and v.noun==e.noun]
        if mode=="cue_guard":
            matches=[(j,v) for j,v in matches if e.cue is not None and v.cue==e.cue]
            chosen=matches[0] if len(matches)==1 else None
        else:chosen=matches[-1] if matches else None
        if chosen is None:
            reason=("cue_missing" if mode=="cue_guard" and e.cue is None else "ambiguous" if len(matches)>1 else "no_match")
            receipts.append(dict(index=i,status=reason,candidates=[j for j,_ in matches],write=False))
            # Cue-free observations are not secretly linked later.
            if not (mode=="cue_guard" and e.cue is None):
                pending.append((i,e))
                if len(pending)>capacity:pending.pop(0);evicted+=1
            continue
        j,v=chosen;pending=[(k,w) for k,w in pending if k!=j]
        desc,fact=(j,i) if v.kind=="description" else (i,j)
        sign=1 if v.colour==e.colour else -1
        links.append(dict(description=desc,fact=fact,sign=sign,committed_at=i))
        receipts.append(dict(index=i,status="linked",candidates=[k for k,_ in matches],write=True,matched=j))
    return dict(mode=mode,window=window,capacity=capacity,links=links,receipts=receipts,
                pending=[i for i,_ in pending],expired=expired,evicted=evicted)
