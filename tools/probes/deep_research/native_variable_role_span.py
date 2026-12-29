"""Research V653: variable-length observed sensory role spans and exact heads.

Common left/right invariant contexts are fitted from variable-length
contrasts only. Source membership is tested *after* unique span location
and includes all ordered sensory fingerprints, not a bag or answer code.
"""
from __future__ import annotations
from dataclasses import dataclass
import re
SHA=re.compile(r"^[0-9a-f]{64}$")
from .native_contextual_role import _fingerprints

@dataclass(frozen=True)
class SpanAnchor:
    left:tuple[str,...]  # nearest first
    right:tuple[str,...]
@dataclass(frozen=True)
class VariableSpanMap:
    anchors:tuple[SpanAnchor,...]
    max_span:int

def fit_variable_span(forms,*,max_span=8,radius=3):
    if not 1<=len(forms)<=16 or type(max_span) is not int or not 1<=max_span<=16 or type(radius) is not int or not 1<=radius<=5:
        raise ValueError("invalid bounded span contrast configuration")
    fitted=[];shared=None
    for family in forms:
        if not 3<=len(family)<=64:raise ValueError("at least three independent spans required")
        rows=[_fingerprints(x) for x in family];n=min(map(len,rows))
        left=0
        while left<n and len({r[left] for r in rows})==1:left+=1
        right=0
        while right<n-left and len({r[-1-right] for r in rows})==1:right+=1
        if not left or not right:raise ValueError("learned two-sided context required")
        spans=tuple(r[left:len(r)-right] for r in rows)
        if len(set(spans))!=len(rows) or any(not 1<=len(x)<=max_span for x in spans):raise ValueError("invalid independent variable role spans")
        if shared is None:shared=spans
        elif shared!=spans:raise ValueError("role spans differ across paired context views")
        fitted.append(SpanAnchor(tuple(reversed(rows[0][max(0,left-radius):left])),rows[0][len(rows[0])-right:len(rows[0])-right+radius]))
    return VariableSpanMap(tuple(fitted),max_span)

def locate_variable_span(vectors,model,guard):
    if type(model) is not VariableSpanMap:raise ValueError("invalid variable span model")
    t=_fingerprints(vectors)
    if not set(t)&set(guard.markers):return None,dict(status="context_declined",candidates=[])
    l={f.left[0] for f in model.anchors};r={f.right[0] for f in model.anchors}
    markers=l|r;candidates=set()
    for a in range(1,len(t)-1):
        if t[a-1] not in l:continue
        for b in range(a+1,min(len(t),a+model.max_span+1)):
            if t[b] not in r:continue
            if any(x in markers for x in t[a:b]):continue
            candidates.add((a,b))
    c=sorted(candidates)
    if len(c)!=1:return None,dict(status="missing" if not c else "ambiguous",candidates=c)
    return c[0],dict(status="unique",span=c[0],candidates=c)

@dataclass(frozen=True)
class SpanSource:
    key:str
    role:tuple[str,...]
    head:str
    def __post_init__(self):
        if not isinstance(self.key,str) or not self.key or type(self.role) is not tuple or not 1<=len(self.role)<=16 or any(not isinstance(x,str) or not SHA.fullmatch(x) for x in self.role) or not isinstance(self.head,str) or not SHA.fullmatch(self.head):
            raise ValueError("invalid active ordered span source head")

def support_span(vectors,span,status,active):
    rows=tuple(active)
    if len(rows)>4096 or any(type(r) is not SpanSource for r in rows) or len(set(rows))!=len(rows):
        raise ValueError("invalid active ordered source view")
    t=_fingerprints(vectors)
    if span is None:
        if status=="unique":raise ValueError("missing unique span")
        return dict(status="unresolved_role",matched_heads=[])
    if status!="unique" or len(span)!=2 or not 0<=span[0]<span[1]<=len(t):raise ValueError("unqualified role span")
    hits=[r for r in rows if r.role==t[span[0]:span[1]]]
    return dict(status="supported" if len(hits)==1 else "unobserved" if not hits else "conflicting",
                matched_heads=sorted(x.head for x in hits))
