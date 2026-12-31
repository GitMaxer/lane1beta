"""Recurrent immutable predicate knowledge M with fixed frame computation.

Source-paired local typed frames are rebuilt from accumulated observations;
old accepted independent checks remain protected. Candidate-only. External
scope/group declarations are not authenticated or factual authority.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict,field
from hashlib import sha256
import json
from .scope_contrast import ContrastPair,_point,_pin
from .scope_frame import FrameRouter,fit_frames
from .scope_microfield import ScopeCandidate

VERSION="scope.knowledge.v1"
MAX_ROWS=1024
def _dump(o):return json.dumps(o,sort_keys=True,separators=(",",":"),allow_nan=False)
def _sha(o):return sha256(_dump(o).encode()).hexdigest()

@dataclass(frozen=True)
class ScopeCheck:
    group:str
    source_sha:str
    expected:str|None
    span:tuple
    def __post_init__(self):
        if type(self.group) is not str or not self.group or len(self.group)>256:
            raise ValueError("check group")
        _pin(self.source_sha)
        if self.expected is not None and (type(self.expected) is not str or not self.expected):
            raise ValueError("explicit held scope or unknown")
        if type(self.span) is not tuple or not 1<=len(self.span)<=128:raise ValueError("bounded context")
        for p in self.span:_point(p)

@dataclass(frozen=True)
class ScopeKnowledge:
    pairs:tuple=()
    # (held observed check, originally admitted). Prior admitted status may
    # only grow; newly learned unknown domains cannot erase old correct ones.
    checks:tuple=()
    _model:FrameRouter|None=field(init=False,repr=False,compare=False)
    _blob:str=field(init=False,repr=False,compare=False)
    _digest:str=field(init=False,repr=False,compare=False)
    def __post_init__(self):
        if type(self.pairs) is not tuple or type(self.checks) is not tuple or len(self.pairs)+len(self.checks)>MAX_ROWS:
            raise ValueError("bounded immutable knowledge")
        if any(type(p) is not ContrastPair for p in self.pairs):raise ValueError("paired source records")
        if any(type(c) is not tuple or len(c)!=2 or type(c[0]) is not ScopeCheck or type(c[1]) is not bool for c in self.checks):
            raise ValueError("qualified check ledger")
        groups=[p.group for p in self.pairs]+[c.group for c,_ in self.checks]
        pins=[s for p in self.pairs for s in (p.positive_sha,p.negative_sha)]+[c.source_sha for c,_ in self.checks]
        if len(set(groups))!=len(groups) or len(set(pins))!=len(pins):
            raise ValueError("source and group disjointness")
        if not self.pairs and self.checks:raise ValueError("checks without knowledge")
        model=fit_frames(self.pairs) if self.pairs else None
        if model is not None:
            for c,accepted in self.checks:
                q=model.read(c.span);good=c.expected is not None and q.context==c.expected
                if q.context is not None and q.context!=c.expected or accepted!=good:
                    raise ValueError("retention/calibration receipt mismatch")
        object.__setattr__(self,"_model",model)
        p=dict(version=VERSION,pairs=[asdict(x) for x in self.pairs],checks=[[asdict(c),a] for c,a in self.checks])
        blob=_dump(dict(payload=p,sha256=_sha(p)))
        if len(blob)>64<<20:raise ValueError("bounded canonical scope journal")
        object.__setattr__(self,"_blob",blob)
        object.__setattr__(self,"_digest",sha256(blob.encode()).hexdigest())
    def model(self):return self._model
    def read(self,x):
        m=self.model()
        return ScopeCandidate("unknown",None,None,None) if m is None else m.read(x)
    def snapshot(self):return self._blob
    def digest(self):return self._digest
    def extend(self,pairs,checks,*,expected_digest,minimum=.5):
        if self.digest()!=expected_digest:raise ValueError("stale knowledge")
        if type(minimum) is not float or not .5<=minimum<=1:
            raise ValueError("held coverage")
        pairs,checks=tuple(pairs),tuple(checks)
        if not pairs or not checks or any(type(c) is not ScopeCheck for c in checks):
            raise ValueError("new paired evidence and held checks required")
        # Stage an independently rebuilt model; the final constructor verifies
        # canonical source and calibration receipts before any owner is returned.
        new_pairs=self.pairs+pairs
        if len(new_pairs)+len(self.checks)+len(checks)>MAX_ROWS:raise ValueError("bounded knowledge")
        m=fit_frames(new_pairs);novel={p.scope for p in pairs};newstats={}
        for c,accepted in self.checks:
            q=m.read(c.span)
            if accepted and q.context!=c.expected:
                raise ValueError("previous qualified scope regressed")
        for s in novel:
            rows=[c for c in checks if c.expected==s]
            if not rows:raise ValueError("independent new-scope checks")
            n=sum(m.read(c.span).context==s for c in rows);newstats[s]=(n,len(rows))
            if n/len(rows)<minimum:raise ValueError("new scope coverage insufficient")
        if not any(c.expected is None for c in checks):raise ValueError("held unknown controls required")
        # All checks are re-evaluated to retain newly admitted prior rows too.
        all_checks=tuple(c for c,_ in self.checks)+checks
        return ScopeKnowledge(new_pairs,tuple((c,c.expected is not None and m.read(c.span).context==c.expected)
                                                  for c in all_checks)),newstats
    @classmethod
    def restore(cls,blob,*,expected_digest=None):
        if type(blob) is not str or len(blob)>64<<20:raise ValueError("bounded snapshot")
        if expected_digest is not None and sha256(blob.encode()).hexdigest()!=_pin(expected_digest):
            raise ValueError("foreign snapshot")
        doc=json.loads(blob);p=doc["payload"]
        if p.get("version")!=VERSION or _sha(p)!=doc["sha256"]:raise ValueError("snapshot checksum/version")
        def points(x):return tuple(tuple(v) for v in x)
        pairs=tuple(ContrastPair(x["group"],x["scope"],x["positive_sha"],x["negative_sha"],points(x["positive"]),points(x["negative"])) for x in p["pairs"])
        checks=tuple((ScopeCheck(c["group"],c["source_sha"],c["expected"],points(c["span"])),ad) for c,ad in p["checks"])
        m=cls(pairs,checks)
        if m.snapshot()!=_dump(doc):raise ValueError("noncanonical scope journal")
        return m
