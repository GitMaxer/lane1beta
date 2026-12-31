"""M165 observed typed relation memory with exact source-qualified decode.
A row stores integer superposition of role-bound synset IDs. Query
unbinds a role and competes against all IDs; source inventory qualifies
the decoded candidate only, never fills missing neighbors. Nested
projection prefixes and explicit separated-role control. Detached.
"""
from dataclasses import dataclass
from hashlib import sha256
from threading import RLock
import numpy as np
from .corpus_context_bank import _digest_array

@dataclass(frozen=True)
class RelationSource:
    subject:str
    raw_pin:str
    edges:tuple # sorted (role,target) observed facts
    @classmethod
    def observe(cls,subject,raw_pin,edges):
        if type(subject)is not str or not subject or type(raw_pin)is not str or len(raw_pin)!=64 or any(type(r)is not str or not r or type(t)is not str or not t for r,t in edges):raise ValueError('observed typed source')
        return cls(subject,raw_pin,tuple(sorted(set(edges))))
    def digest(self):return sha256(repr((self.subject,self.raw_pin,self.edges)).encode()).hexdigest()

class RelationAtlas:
    def __init__(self,identities,roles,seed,width=1024):
        if len(identities)<2 or len(set(identities))!=len(identities) or len(set(roles))!=len(roles) or width<1:raise ValueError('unique bounded atlas')
        self.ids=tuple(identities);self.index={v:i for i,v in enumerate(self.ids)};self.width=width;rand=np.random.default_rng(seed)
        self._keys=rand.integers(0,2,size=(len(self.ids),width),dtype=np.int8);self._keys*=2;self._keys-=1
        self._roles={r:rand.choice((-1,1),size=width).astype(np.int8) for r in sorted(roles)}
        self._keys.setflags(write=False)
        for q in self._roles.values():q.setflags(write=False)
        self.pin=sha256(repr((self.ids,tuple(sorted(self._roles)),seed,width,_digest_array(self._keys))).encode()).hexdigest()
    def contribution(self,role,target):
        if role not in self._roles or target not in self.index:raise ValueError('current atlas role/target')
        return self._roles[role].astype(np.int32)*self._keys[self.index[target]].astype(np.int32)
    def scores(self,bound,role,width):
        if type(width)is not int or not 1<=width<=self.width or role not in self._roles or bound.shape!=(self.width,):raise ValueError('qualified relation prefix')
        q=bound[:width]*self._roles[role][:width]
        if int(np.max(abs(q)))*width>=2**24:raise ValueError('score outside exact fp32 integer budget')
        q=q.astype(np.float32);out=np.empty(len(self.ids),dtype=np.float32)
        for i in range(0,len(out),8192):out[i:i+8192]=self._keys[i:i+8192,:width].astype(np.float32)@q
        return out/width

@dataclass(frozen=True)
class RelationCandidate:
    pin:str
    role:str
    width:int
    layout:str
    targets:tuple
    support:float
    margin:float

@dataclass(frozen=True)
class RelationReceipt:
    candidate:RelationCandidate
    source_proof:tuple

class RelationMicrozone:
    def __init__(self,atlas,source,*,layout='joint'):
        if type(atlas)is not RelationAtlas or type(source)is not RelationSource or source.subject not in atlas.index or source!=RelationSource.observe(source.subject,source.raw_pin,source.edges) or layout not in ('joint','split'):raise ValueError('current observed source and atlas')
        self.atlas=atlas;self._source=source;self.layout=layout;self._active=set(source.edges);self._retired=set();self._generation=0;self._lock=RLock()
        self._memory=self._rebuild();self._pin=self._make_pin()
    def _rebuild(self):
        if self.layout=='joint':
            m=np.zeros(self.atlas.width,np.int32)
            for role,target in sorted(self._active):m+=self.atlas.contribution(role,target)
            return m
        out={}
        for role,target in sorted(self._active):
            if role not in out:out[role]=np.zeros(self.atlas.width,np.int32)
            out[role]+=self.atlas.contribution(role,target)
        return out
    def _make_pin(self):return sha256(repr((self.atlas.pin,self._source.digest(),self.layout,self._generation,tuple(sorted(self._active)),tuple(sorted(self._retired)))).encode()).hexdigest()
    def pin(self):
        with self._lock:return self._pin
    def degree(self):return len(self._active)
    def role_count(self,role):return sum(r==role for r,t in self._active)
    def hypotheses(self,role,width,*,expected_pin):
        with self._lock:
            if expected_pin!=self._pin:return None
            k=self.role_count(role)
            if not k:return None
            m=self._memory if self.layout=='joint' else self._memory[role];s=self.atlas.scores(m,role,width)
            if not 0<k<len(s):raise ValueError('bounded candidate count')
            top=np.argpartition(s,-(k+1))[-(k+1):];order=sorted(map(int,top),key=lambda j:(-float(s[j]),j));selected=order[:k]
            # A tie at boundary is always uncertain. No arbitrary tie-based
            # observed relation fill. Internal ties within selected set fine.
            support=float(min(s[j] for j in selected));gap=support-float(s[order[k]])
            return RelationCandidate(self._pin,role,width,self.layout,tuple(sorted(self.atlas.ids[j] for j in selected)),support,max(0.,gap))
    def qualify(self,q,*,expected_pin,min_support=-1.,min_margin=0.):
        with self._lock:
            if type(q)is not RelationCandidate or expected_pin!=self._pin or q.pin!=self._pin or q.layout!=self.layout or not np.isfinite(min_support) or not np.isfinite(min_margin) or min_margin<0:return None
            fresh=self.hypotheses(q.role,q.width,expected_pin=expected_pin)
            if fresh!=q or q.support<min_support or q.margin<=0 or q.margin<min_margin:return None
            expected=tuple(sorted(t for r,t in self._active if r==q.role))
            if q.targets!=expected:return None
            # Verify decoded candidate only. No fallback from expected.
            proof=tuple(sha256(repr((self._source.raw_pin,self._source.subject,q.role,t)).encode()).hexdigest() for t in q.targets)
            return RelationReceipt(q,proof)
    def revoke(self,role,target,*,expected_pin,expected_source):
        with self._lock:
            edge=(role,target)
            if expected_pin!=self._pin or expected_source!=self._source.digest() or edge not in self._active:raise ValueError('stale or absent observed relation')
            d=self.atlas.contribution(role,target);self._active.remove(edge);self._retired.add(edge)
            if self.layout=='joint':self._memory-=d
            else:
                self._memory[role]-=d
                if not self.role_count(role):del self._memory[role]
            self._generation+=1;self._pin=self._make_pin();return self._pin
    def diagnostic(self):
        with self._lock:
            m=self._memory
            return _digest_array(m) if self.layout=='joint' else tuple(sorted((k,_digest_array(v)) for k,v in m.items()))
