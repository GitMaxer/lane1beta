"""Current source/context named route factored in native token coordinates."""
from dataclasses import dataclass
from ..y286.bridge import qualified
from ..y276.bank import canonical,digest
from ..y350.relation import key,CONTEXT
from ..y373.resolver import grams,places
from ..y374.resolver import Resolver as Source
SENTINEL=2**31-1
@dataclass(frozen=True,slots=True)
class ContextSpan:
    ctx:str
    span:tuple
    right:tuple

class Route:
    def __init__(self,memory,source_training,context_training):
        self._memory=memory;self._body=memory.owner
        ct={k:tuple(tuple(v) for v in rows) for k,rows in context_training.items()}
        if set(ct)!=set(CONTEXT) or any(len(v)<2 for v in ct.values()):raise ValueError('source-context calibration')
        present={k:set().union(*(grams(v) for v in rows)) for k,rows in ct.items()}
        spans=[]
        for ctx,rows in ct.items():
            shared=set.intersection(*(grams(v) for v in rows))
            cand=shared-set().union(*(v for k,v in present.items() if k!=ctx))
            if not cand:continue
            longest=max(map(len,cand))
            for span in sorted(v for v in cand if len(v)==longest):
                pp=[places(v,span) for v in rows]
                if not all(len(v)==1 for v in pp):continue
                right=tuple(sorted({t[i[0]+len(span)] if i[0]+len(span)<len(t) else None for t,i in zip(rows,pp,strict=True)},key=repr))
                spans.append(ContextSpan(ctx,span,right))
        self._contexts=tuple(spans)
        if set(s.ctx for s in spans)!=set(CONTEXT):raise ValueError('context unidentified')
        forms={}
        for source,rows in source_training.items():
            k=key(source,'A');rr=[]
            for row in rows:
                t=tuple(row);v=self._context(t)
                if v is None or v[0]!='A':raise ValueError('A source training context')
                rr.append(v[1])
            forms[k]=rr
        self._source=Source(memory,forms);targets={}
        for source in source_training:
            for ctx in CONTEXT:
                k=key(source,ctx)
                try:p,ps=qualified(memory,k)
                except (ValueError,AssertionError):continue
                targets[k]=(p,tuple(ps))
        self._targets=targets;self._seal=self._pin()
    def _pin(self):
        return digest(canonical([self._memory.generation,self._memory.epoch,self._source._seal,[(s.ctx,s.span,s.right) for s in self._contexts],[(k,p,q) for k,(p,q) in sorted(self._targets.items())]]))
    def _context(self,t):
        if SENTINEL in t:return None
        found=[]
        for s in self._contexts:
            for i in places(t,s.span):found.append((s,i))
        if len(found)!=1:return None
        s,i=found[0];j=i+len(s.span);right=t[j] if j<len(t) else None
        if right not in s.right:return None
        return s.ctx,t[:i]+(SENTINEL,)+t[j:]
    def route(self,ids):
        if not self._memory.current() or not self._memory.content_current() or self._seal!=self._pin():raise ValueError('stale or corrupt factorized routes')
        t=tuple(ids)
        if not t or any(type(i) is not int or i<0 for i in t):raise ValueError('native token ids')
        c=self._context(t)
        if c is None:return None
        ctx,x=c;a=self._source.route(x)
        if a is None:return None
        k=key(a[0][5],ctx);old=self._targets.get(k)
        if old is None:return None
        p,q=qualified(self._memory,k)
        if p!=old[0] or canonical(q)!=canonical(old[1]):return None
        return k,p,q
    def refresh(self,memory):
        if memory.owner is not self._body or not memory.current() or not memory.content_current() or self._seal!=self._pin():raise ValueError('foreign or stale memory')
        removed_sources=self._source.refresh(memory);current={}
        for k,(p,q) in self._targets.items():
            try:pp,qq=qualified(memory,k)
            except (ValueError,AssertionError):continue
            if pp==p and canonical(qq)==canonical(q):current[k]=(p,q)
        removed_targets=len(self._targets)-len(current);self._targets=current;self._memory=memory;self._seal=self._pin()
        return dict(removed_sources=removed_sources,removed_targets=removed_targets)
