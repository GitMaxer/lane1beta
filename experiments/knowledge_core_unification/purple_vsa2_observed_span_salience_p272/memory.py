"""Bounded lexical salience from observed, not inferred, source documents."""
from dataclasses import dataclass
from collections import Counter
from math import log
from hashlib import sha256
import json
from experiments.knowledge_core_unification.purple_vsa2_source_span_plan_p266.plan import make_plan,verify
@dataclass(frozen=True,slots=True)
class SalienceView:
    owner:str
    epoch:int
    count:int
    frequencies:tuple[tuple[bytes,int],...]
    digest:str
    def weight(self,raw):
        n=dict(self.frequencies).get(raw,0)
        return min(4.,1.+log((self.count+1)/(n+1))) if n else 1.
class ObservedMemory:
    def __init__(self,owner,pin,split,encode,stop):
        if not isinstance(owner,str) or not owner:raise ValueError('owner')
        self.owner=owner;self.pin=pin;self.split=split;self.encode=encode;self.stop=frozenset(stop);self.epoch=0;self._docs={};self._df=Counter()
    def observe(self,text,ids,plan=None):
        p=make_plan(text,self.pin,self.split,self.encode,ids,self.stop)
        if plan is not None and not verify(plan,text,self.pin,self.split,self.encode,ids,self.stop):raise ValueError('unverified plan')
        if p.input_digest in self._docs:return False
        atoms=frozenset(s.raw.strip() for s in p.spans if s.lexical);self._docs[p.input_digest]=(p.digest,atoms);self._df.update(atoms);self.epoch+=1;return True
    def revoke(self,source_digest):
        if source_digest not in self._docs:return False
        _,atoms=self._docs.pop(source_digest)
        for k in atoms:
            self._df[k]-=1
            if self._df[k]==0:del self._df[k]
        self.epoch+=1;return True
    def view(self):
        freq=tuple(sorted(self._df.items()));body=[self.owner,self.pin,self.epoch,[[k.hex(),v] for k,v in freq],sorted((k,p) for k,(p,_) in self._docs.items())];digest=sha256(json.dumps(body,separators=(',',':')).encode()).hexdigest();return SalienceView(self.owner,self.epoch,len(self._docs),freq,digest)
    def recognizes(self,view):return type(view) is SalienceView and view==self.view()
    def has_observation(self,source_digest,plan_digest):
        r=self._docs.get(source_digest);return r is not None and r[0]==plan_digest
