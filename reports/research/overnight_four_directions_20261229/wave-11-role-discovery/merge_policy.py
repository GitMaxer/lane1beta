"""Small opt-in adapter for the real core's implicit.update(explicit) seam.
Only resolves identical source fillers; multi-span overlap belongs to the
occurrence guard. Explicit conflicting bindings fail closed.
"""
from collections import defaultdict

def explicit_priority(implicit,explicit):
    """Preserve unrelated implicit proposals; explicit source ownership wins.

    Empty explicit does not mean authoritative empty. The stronger FrameGuard
    policy is separate and needed to reject unrelated global proposals.
    """
    claims=defaultdict(set)
    for canon,fill in explicit.items():
        if not isinstance(canon,str) or not canon or not isinstance(fill,str) or not fill:
            raise ValueError('invalid binding')
        claims[fill.casefold()].add(canon)
    if any(len(v)>1 for v in claims.values()):
        raise ValueError('multiple explicit roles claim identical source filler')
    result={}
    for canon,fill in implicit.items():
        if fill.casefold() not in claims:
            result[canon]=fill
    result.update(explicit)
    return result

def span_priority(utterance,implicit,explicit):
    """Refinement matching the native literal-span rule, not Unicode casefold.

    This narrower gate only handles identical observed source spans. Partial
    overlaps of different-length fillers need occurrence-aware representation.
    An ambiguous explicit claim raises before caller starts physical work.
    """
    import re
    from ziwago.cognition.memory.role_filler import _literal_span_pattern
    def spans(label):
        if not isinstance(label,str):raise ValueError('invalid filler')
        return frozenset(m.span() for m in re.finditer(_literal_span_pattern(label),utterance,flags=re.I)) if label else frozenset()
    claimed=defaultdict(set)
    for canon,fill in explicit.items():
        if not isinstance(canon,str) or not canon:raise ValueError('invalid role')
        for s in spans(fill):claimed[s].add(canon)
    if any(len(x)>1 for x in claimed.values()):
        raise ValueError('multiple explicit roles claim identical observed span')
    result={canon:fill for canon,fill in implicit.items() if not (spans(fill)&claimed.keys())}
    result.update(explicit)
    return result
