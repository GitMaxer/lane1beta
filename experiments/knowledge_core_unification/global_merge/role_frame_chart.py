"""Role orientation learned in qualified local ordered-frame geometry.

A scope label and actor slot are different hypotheses. Numeric frame matches
are only candidates. Independent observed actor-slot groups qualify an
orientation for each frame; contradictory or unknown calibration disqualifies
that frame, not the entire scope. No token IDs in input or output.
"""
from dataclasses import dataclass,field
from hashlib import sha256
import json
from ..hmce.vsa2_projector.scope_knowledge import ScopeKnowledge
from ..hmce.vsa2_projector.scope_contrast import _pin,_point,span
from ..hmce.vsa2_projector.scope_frame import TypedFrame
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt,input_pin
from ..hmce.vsa2_residual.role_block_bridge import arrange_slots,pin_string
from ..hmce.vsa2_residual.block_operator import ROLE_SCHEMA

def _digest(o):return sha256(json.dumps(o,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def frame_pin(f):
    return _digest((f.scope,f.anchor_index,f.pattern,f.anchors,f.support))

def matches(model,x):
    q=model.read(x)
    if q.context is None:return ()
    return tuple(frame_pin(f) for f in model.frames if f.scope==q.context and len(x)==len(f.pattern)
                 and x[f.anchor_index] in f.anchors and all(p is None or i==f.anchor_index or p==x[i] for i,p in enumerate(f.pattern)))

@dataclass(frozen=True)
class RoleObservation:
    group:str
    source_sha:str
    scope:str|None
    actor:int|None
    span:tuple
    def __post_init__(self):
        if type(self.group) is not str or not self.group:raise ValueError("observation group")
        _pin(self.source_sha)
        if self.scope is None:
            if self.actor is not None:raise ValueError("unknown has no role")
        elif type(self.scope) is not str or not self.scope or type(self.actor) is not int or self.actor not in (0,1):
            raise ValueError("independently observed actor slot")
        if type(self.span) is not tuple or not 1<=len(self.span)<=128:raise ValueError("bounded context")
        for p in self.span:_point(p)

@dataclass(frozen=True)
class RoleCandidate:
    status:str
    scope:str|None
    actor:int|None
    frame_pins:tuple
    execution_permitted:bool=False
    def __post_init__(self):
        if self.execution_permitted is not False:raise ValueError("no execution authority")
        if self.status not in ("candidate","unknown") or (self.status=="candidate")!=(type(self.actor) is int and self.actor in (0,1)):
            raise ValueError("candidate readiness")
        if self.status=="candidate" and (type(self.scope) is not str or not self.scope or not self.frame_pins):
            raise ValueError("typed evidence required")

@dataclass(frozen=True)
class RoleFrameChart:
    knowledge:ScopeKnowledge
    qualified:tuple
    evidence_pins:tuple
    group_inventory:tuple
    _pin_cache:str=field(init=False,repr=False,compare=False)
    def __post_init__(self):
        if type(self.knowledge) is not ScopeKnowledge or self.knowledge.model() is None or type(self.qualified) is not tuple:
            raise ValueError("qualified immutable chart")
        known={frame_pin(f) for f in self.knowledge.model().frames}
        if self.qualified!=tuple(sorted(set(self.qualified))) or any(type(r) is not tuple or len(r)!=2 or r[0] not in known or type(r[1]) is not int or r[1] not in (0,1) for r in self.qualified):
            raise ValueError("canonical role frame geometry")
        if len({f for f,a in self.qualified})!=len(self.qualified):raise ValueError("conflicting qualified frame")
        for seq in (self.evidence_pins,self.group_inventory):
            if type(seq) is not tuple or seq!=tuple(sorted(set(seq))) or any(type(v) is not str or not v for v in seq):
                raise ValueError("canonical evidence inventory")
        if len(self.evidence_pins)!=len(self.group_inventory):raise ValueError("paired role evidence inventory")
        for pin in self.evidence_pins:_pin(pin)
        object.__setattr__(self,"_pin_cache",_digest(("role-frame-chart.v1",self.knowledge.digest(),self.qualified,self.evidence_pins,self.group_inventory)))
    def digest(self):return self._pin_cache
    def read(self,tokens,spans):
        x=span(tokens,spans);m=self.knowledge.model()
        q=m.read(x)
        if q.context is None:return RoleCandidate("unknown",None,None,())
        allowed=dict(self.qualified)
        rows=tuple(f for f in matches(m,x) if f in allowed)
        votes={allowed[r] for r in rows}
        if len(votes)!=1:return RoleCandidate("unknown",q.context,None,rows)
        a,=votes
        return RoleCandidate("candidate",q.context,a,rows)

def fit_role_chart(knowledge,fit,cal):
    if type(knowledge) is not ScopeKnowledge or knowledge.model() is None:raise ValueError("current qualified frame knowledge")
    fit,cal=tuple(fit),tuple(cal);allrows=fit+cal
    if not fit or not cal or len(allrows)>4096 or any(type(r) is not RoleObservation for r in allrows):
        raise ValueError("role fit/cal evidence required")
    prior_groups={p.group for p in knowledge.pairs}|{c.group for c,_ in knowledge.checks}
    prior_pins={x for p in knowledge.pairs for x in (p.positive_sha,p.negative_sha)}|{c.source_sha for c,_ in knowledge.checks}
    g={r.group for r in allrows};s={r.source_sha for r in allrows}
    if len(g)!=len(allrows) or len(s)!=len(allrows) or g&prior_groups or s&prior_pins:
        raise ValueError("independent scope/role fit/cal sources")
    m=knowledge.model();evidence={}
    for r in fit:
        q=m.read(r.span)
        for f in matches(m,r.span):
            evidence.setdefault(f,[]).append(r.actor if q.context==r.scope else None)
    qualified={f:v[0] for f,v in evidence.items() if len(v)>=2 and v[0] in (0,1) and len(set(v))==1}
    support=set();blocked=set()
    for r in cal:
        q=m.read(r.span)
        for f in matches(m,r.span):
            if f not in qualified:continue
            if r.scope==q.context and r.actor==qualified[f]:support.add(f)
            else:blocked.add(f)
    final=tuple(sorted((f,a) for f,a in qualified.items() if f in support and f not in blocked))
    return RoleFrameChart(knowledge,final,tuple(sorted(s)),tuple(sorted(g)))

@dataclass(frozen=True,eq=False)
class RoleFrameBlock:
    status:str
    schema:str
    chart_pin:str
    source_sha:str
    view_sha:str|None
    context:str|None
    actor:int|None
    vector:object
    frame_pins:tuple=()
    execution_permitted:bool=False
    def __post_init__(self):
        if self.execution_permitted is not False:raise ValueError("no execution authority")
    @property
    def witnessed(self):return None

def route_frame_role(chart,tokens,spans,receipt,*,expected_chart_pin,expected_source_sha,context_map):
    """No inferred scope may become an observed receipt. Exact frame role is
    an independently calibrated candidate, not an asserted world fact."""
    p=pin_string(expected_chart_pin);source=pin_string(expected_source_sha)
    def finish(status,v=None,c=None,a=None,x=None,f=()):
        return RoleFrameBlock(status,ROLE_SCHEMA,p,source,v,c,a,x,f)
    if type(chart) is not RoleFrameChart or chart.digest()!=p:return finish("foreign_chart")
    if type(context_map) is not tuple or not context_map or any(type(r) is not tuple or len(r)!=2 or any(type(x) is not str or not x for x in r) for r in context_map):
        raise ValueError("explicit scope aliases")
    if len({r[0] for r in context_map})!=len(context_map) or len({r[1] for r in context_map})!=len(context_map):
        raise ValueError("one-to-one scope aliases")
    if type(receipt) is not ContextReceipt or receipt.origin!="observed" or receipt.source_sha!=source:
        return finish("independent_context_required")
    v=input_pin(tokens,spans)
    if receipt.view_sha!=v:return finish("source_view_mismatch",v)
    q=chart.read(tokens,spans)
    if q.status!="candidate":return finish("unknown_orientation",v,receipt.context)
    if dict(context_map).get(q.scope)!=receipt.context:return finish("scope_disagreement",v,receipt.context)
    return finish("candidate",v,receipt.context,q.actor,arrange_slots(tokens,spans,q.actor),q.frame_pins)
