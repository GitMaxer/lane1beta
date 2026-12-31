"""Detached admission reference, not production code or semantic inference."""
from typing import NamedTuple
import math
class Decision(NamedTuple):
    action: str
    pole: int | None

def decide(source, owners, similarities, capacity=4096, threshold=.985):
    """owners: ordered full-source token tuples in row order, no response IDs."""
    source=tuple(source)
    if not source or any(type(t) is not int or t<0 for t in source):
        raise ValueError("nonempty exact sensory IDs required")
    if len(owners)!=len(similarities) or not all(math.isfinite(float(s)) for s in similarities):
        raise ValueError("unaligned or nonfinite evidence")
    if len(set(owners))!=len(owners):
        raise ValueError("duplicate provenance")
    if source in owners:
        idx=owners.index(source)
        # Native writer would select the highest similarity. Do not pass an
        # exact repeat to it if numerical drift/ties would choose another row.
        if float(similarities[idx])>=threshold and idx==max(range(len(owners)),key=lambda i: similarities[i]):
            return Decision("repeat",idx)
        return Decision("defer_drift",None)
    if len(owners)>=capacity:
        return Decision("defer_capacity",None)
    if similarities and max(similarities)>=threshold:
        return Decision("defer_collision",None)
    return Decision("allocate",len(owners))
