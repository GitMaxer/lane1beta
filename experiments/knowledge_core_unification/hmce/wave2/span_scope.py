"""Source-trained local scope envelope compiler; never treats silence as truth.

Annotations specify exact UTF-8 markers around a content span. The learner
qualifies recurring envelope patterns on independently declared fit and
calibration groups. A deterministic stack composes nested supported envelopes.
This is a bounded grammar scaffold, not unrestricted syntactic scope inference.
"""
from collections import defaultdict
from dataclasses import dataclass
from classifier import digest,raw_check

KINDS=("asserted","negated","conditional","quoted","uncertain","mentioned")

@dataclass(frozen=True)
class ScopeRow:
    source:str
    group:str
    split:str
    raw:bytes
    start:int
    content_start:int
    content_end:int
    end:int
    kind:str
    def validate(self):
        raw_check(self.raw)
        if any(type(x) is not str or not x or len(x)>256 for x in (self.source,self.group)) or self.split not in ("fit","cal") or self.kind not in KINDS:
            raise ValueError("scope annotation")
        if any(type(x) is not int for x in (self.start,self.content_start,self.content_end,self.end)) or not 0<=self.start<self.content_start<self.content_end<self.end<=len(self.raw):
            raise ValueError("scope offsets")
        for a,b in ((0,self.start),(self.start,self.content_start),(self.content_start,self.content_end),(self.content_end,self.end),(self.end,len(self.raw))):
            self.raw[a:b].decode("utf8")
        if max(self.content_start-self.start,self.end-self.content_end)>64:raise ValueError("marker cap")
    @property
    def pin(self):
        return digest([self.source,self.group,self.split,self.raw.hex(),self.start,self.content_start,self.content_end,self.end,self.kind])
    @property
    def pattern(self):
        return self.raw[self.start:self.content_start],self.raw[self.content_end:self.end]

@dataclass(frozen=True)
class Span:
    start:int
    content_start:int
    content_end:int
    end:int
    kind:str
    parent_start:int|None
    witnesses:tuple[str,...]

class ScopeAtlas:
    def __init__(self,rows):
        rows=tuple(rows)
        if len(rows)>4096:raise ValueError("scope source cap")
        groups={};ids=set();bank=defaultdict(list)
        for r in rows:
            if type(r) is not ScopeRow:raise TypeError("scope row")
            r.validate()
            if r.source in ids or groups.setdefault(r.group,r.split)!=r.split:raise ValueError("duplicate or split leakage")
            ids.add(r.source);bank[r.pattern].append(r)
        self.patterns={}
        self.conflicts=set()
        for p,rs in bank.items():
            kinds={r.kind for r in rs}
            if len(kinds)!=1:self.conflicts.add(p[0]);continue
            if any(len({r.group for r in rs if r.split==s})<2 for s in ("fit","cal")):continue
            self.patterns[p]=(next(iter(kinds)),tuple(sorted(r.pin for r in rs)))
        opens=defaultdict(list)
        for p in self.patterns:opens[p[0]].append(p)
        for o,ps in opens.items():
            if len(ps)>1 or o in self.conflicts:self.conflicts.add(o)
        self.openmap={o:ps[0] for o,ps in opens.items() if o not in self.conflicts}
        self.pin=digest(["hmce2:scope-envelope:v2",sorted(r.pin for r in rows)])
    def compile(self,raw):
        raw_check(raw);stack=[];out=[];i=0
        # Exact byte patterns; ambiguous opens, unmatched closings and crossing
        # envelopes are refused rather than silently reinterpreted.
        closers={p[1] for p in self.patterns}
        while i<len(raw):
            conflict=[m for m in self.conflicts if raw.startswith(m,i)]
            if conflict:return self._result(raw,"conflict",(),i)
            if stack and raw.startswith(stack[-1][1][1],i):
                start,p,cs=stack.pop();end=i+len(p[1]);k,pins=self.patterns[p]
                if i<=cs:return self._result(raw,"unknown",(),i)
                out.append(Span(start,cs,i,end,k,stack[-1][0] if stack else None,pins))
                i=end;continue
            opens=[o for o in self.openmap if raw.startswith(o,i)]
            close=[c for c in closers if raw.startswith(c,i)]
            if len(opens)>1:return self._result(raw,"conflict",(),i)
            if opens:
                p=self.openmap[opens[0]]
                stack.append((i,p,i+len(p[0])));i+=len(p[0])
                if len(stack)>16:return self._result(raw,"unknown",(),i)
                continue
            if close:return self._result(raw,"unknown",(),i)
            i+=1
        if stack:return self._result(raw,"unknown",(),stack[-1][0])
        return self._result(raw,"candidate" if out else "unknown",tuple(sorted(out,key=lambda s:s.start)),None)
    def _result(self,raw,status,spans,error):
        from hashlib import sha256
        return dict(status=status,raw_sha256=sha256(raw).hexdigest(),model_pin=self.pin,
                    spans=spans,error_offset=error,authority=False,execution_permitted=False)
    def current(self,raw,r):return r==self.compile(raw)
