"""Current source-qualified learned exact native token-span route."""
from dataclasses import dataclass
from ..y286.bridge import qualified
from ..y276.bank import canonical,digest

def grams(t):
    return {t[i:i+k] for k in range(2,min(8,len(t))+1) for i in range(len(t)-k+1)}

def places(t,span):
    return tuple(i for i in range(len(t)-len(span)+1) if t[i:i+len(span)]==span)

def boundary(t,i,span):
    return (t[i-1] if i else None,t[i+len(span)] if i+len(span)<len(t) else None)

@dataclass(frozen=True,slots=True)
class Signature:
    key:tuple
    proof:str
    pins:tuple
    span:tuple
    bounds:tuple

class Resolver:
    def __init__(self,memory,training):
        self._memory=memory;self._body=memory.owner
        wordings={}
        for k,forms in training.items():
            k=tuple(k);forms=tuple(tuple(t) for t in forms)
            if len(forms)!=2 or any(not t or any(type(i) is not int or i<0 for i in t) for t in forms):raise ValueError('two trained token wordings')
            wordings[k]=forms
        common={k:grams(v[0])&grams(v[1]) for k,v in wordings.items()}
        present={k:grams(v[0])|grams(v[1]) for k,v in wordings.items()}
        self._signatures=[]
        for k,forms in wordings.items():
            p,q=qualified(memory,k)
            others=set().union(*(v for k0,v in present.items() if k0!=k))
            cand=common[k]-others
            if not cand:continue
            maxlen=max(map(len,cand))
            for span in sorted(v for v in cand if len(v)==maxlen):
                pp=[places(t,span) for t in forms]
                if not all(len(v)==1 for v in pp):continue
                bounds=tuple(sorted({boundary(t,i[0],span) for t,i in zip(forms,pp,strict=True)},key=repr))
                self._signatures.append(Signature(k,p,tuple(q),span,bounds))
        self._signatures=tuple(self._signatures);self._seal=self._pin()
    def _pin(self):
        return digest(canonical([self._memory.generation,self._memory.epoch,[(s.key,s.proof,s.pins,s.span,s.bounds) for s in self._signatures]]))
    def route(self,ids,*,exclude=None):
        """Refuse any ambiguous span, even if additional span has invalid boundary."""
        if not self._memory.current() or not self._memory.content_current() or self._seal!=self._pin():raise ValueError('stale or corrupt source routes')
        t=tuple(ids)
        if not t or any(type(i) is not int or i<0 for i in t):raise ValueError('native token ids')
        occupied=[]
        for s in self._signatures:
            if s.key==exclude:continue
            for i in places(t,s.span):occupied.append((s,i))
        if len(occupied)!=1:return None
        s,i=occupied[0]
        if boundary(t,i,s.span) not in s.bounds:return None
        p,q=qualified(self._memory,s.key)
        if p!=s.proof or canonical(q)!=canonical(s.pins):return None
        return s.key,p,q
    def refresh(self,memory):
        if memory.owner is not self._body or not memory.current() or not memory.content_current() or self._seal!=self._pin():raise ValueError('foreign or stale memory')
        valid=[]
        for s in self._signatures:
            try:p,q=qualified(memory,s.key)
            except (ValueError,AssertionError):continue
            if p==s.proof and canonical(q)==canonical(s.pins):valid.append(s)
        removed=len(self._signatures)-len(valid);self._memory=memory;self._signatures=tuple(valid);self._seal=self._pin();return removed
