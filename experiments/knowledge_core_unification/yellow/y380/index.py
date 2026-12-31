"""Exact bounded ngram inverted index, source-qualified batch."""
from collections import Counter
from ..y286.bridge import qualified
from ..y276.bank import canonical,digest
from ..y373.resolver import Signature,grams,places,boundary
from ..y374.resolver import Resolver as Scalar

def build(signatures):
    index={}
    for i,s in enumerate(signatures):index.setdefault(s.span,[]).append(i)
    return {k:tuple(v) for k,v in index.items()}
def scan(t,index,lengths):
    return [(j,i) for n in lengths for i in range(len(t)-n+1) for j in index.get(t[i:i+n],())]
class Resolver(Scalar):
    def __init__(self,memory,training):
        self._memory=memory;self._body=memory.owner;wordings={}
        for k,forms in training.items():
            k=tuple(k);forms=tuple(tuple(t) for t in forms)
            if len(forms)!=2 or any(not t or any(type(i) is not int or i<0 for i in t) for t in forms):raise ValueError('two trained token wordings')
            wordings[k]=forms
        common={k:grams(v[0])&grams(v[1]) for k,v in wordings.items()}
        present={k:grams(v[0])|grams(v[1]) for k,v in wordings.items()};counts=Counter(g for vv in present.values() for g in vv)
        sig=[]
        for k,forms in wordings.items():
            p,q=qualified(memory,k);cand={v for v in common[k] if counts[v]==1}
            if not cand:continue
            maxlen=max(map(len,cand))
            for span in sorted(v for v in cand if len(v)==maxlen):
                pp=[places(t,span) for t in forms]
                if not all(len(v)==1 for v in pp):continue
                bounds=tuple(sorted({boundary(t,i[0],span) for t,i in zip(forms,pp,strict=True)},key=repr))
                sig.append(Signature(k,p,tuple(q),span,bounds))
        self._signatures=tuple(sig);self._seal=self._pin();self._issued_source_seal=self._seal;self._rebuild()
    def _index_digest(self):
        return digest(canonical([self._seal,sorted(self._index.items()),self._lengths]))
    def _rebuild(self):
        self._index=build(self._signatures);self._lengths=tuple(sorted({len(v) for v in self._index}));self._index_seal=self._index_digest()
    def _index_current(self):
        # Never let a self-rehashed posting table change exact matching or
        # ambiguity. Reconstruct the bounded source-proven directory once per
        # batch; checking only the derived hash cannot prove construction.
        expected=build(self._signatures)
        return (self._issued_source_seal==self._seal==self._pin() and
                self._index==expected and self._lengths==tuple(sorted({len(v) for v in expected})) and
                self._index_seal==self._index_digest())
    def route_many(self,requests):
        if not self._memory.current() or not self._memory.content_current() or not self._index_current():
            raise ValueError('stale or corrupt source routes/index')
        epoch=self._memory.epoch;requests=tuple(requests)
        if not 1<=len(requests)<=65536:raise ValueError('bounded routes')
        out=[];current={}
        for ids,exclude in requests:
            t=tuple(ids)
            if not t or any(type(i) is not int or i<0 for i in t):raise ValueError('native token ids')
            occupied=[(self._signatures[j],i) for j,i in scan(t,self._index,self._lengths) if self._signatures[j].key!=exclude]
            if len(occupied)!=1:out.append(None);continue
            s,i=occupied[0];left,right=boundary(t,i,s.span)
            if left not in {a for a,_ in s.bounds} or right not in {b for _,b in s.bounds}:out.append(None);continue
            if s.key not in current:current[s.key]=qualified(self._memory,s.key)
            p,q=current[s.key]
            out.append((s.key,p,q) if p==s.proof and canonical(q)==canonical(s.pins) else None)
        if not self._memory.current() or self._memory.owner._atlas.epoch!=epoch or not self._index_current():raise ValueError('source changed')
        return tuple(out)
    def route(self,ids,*,exclude=None):return self.route_many(((ids,exclude),))[0]
    def refresh(self,memory):
        if not self._index_current():raise ValueError('corrupt index')
        n=super().refresh(memory);self._issued_source_seal=self._seal;self._rebuild();return n
