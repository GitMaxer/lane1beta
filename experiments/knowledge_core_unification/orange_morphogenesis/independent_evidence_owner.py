"""M374 independent-group signed observed evidence over typed HDC M.
Explicit polarity only, absent measurement is unknown. Same-group repeats
never inflate support; mixed group abstains. Opposing independent groups
remain conflict (not majority overwrite). Trusted observation owner
supplies groups/raw measurements; no source authentication/inference.
"""
from dataclasses import dataclass
from hashlib import sha256
from threading import RLock
from .typed_semantic_microzone import RelationSource,RelationAtlas
from .typed_relation_composition import TypedRelationComposition
@dataclass(frozen=True)
class EvidencePacket:
    source:str
    group:str
    subject:str
    raw_pin:str
    claims:tuple # (role,target,polarity +1/-1)
    @classmethod
    def observe(cls,source,group,subject,raw_pin,claims):
        rows=tuple(claims)
        if any(type(x)is not str or not x for x in (source,group,subject,raw_pin)) or len(raw_pin)!=64 or any(c not in '0123456789abcdef'for c in raw_pin)or any(type(x)not in (tuple,list)or len(x)!=3 for x in rows):raise ValueError('canonical explicit observed evidence')
        if any(type(r)is not str or not r or type(t)is not str or not t or type(p)is not int or p not in (-1,1)for r,t,p in rows):raise ValueError('explicit signed evidence')
        return cls(source,group,subject,raw_pin,tuple(sorted({tuple(x)for x in rows})))
    def digest(self):return sha256(repr((self.source,self.group,self.subject,self.raw_pin,self.claims)).encode()).hexdigest()
@dataclass(frozen=True)
class EvidenceReceipt:
    owner_pin:str
    subject:str
    role:str
    target:str
    status:str
    positive_groups:tuple
    negative_groups:tuple
    mixed_groups:tuple
    observed_proofs:tuple
    typed_witness:object
    execution_permitted:bool=False
def _votes(records,role,target,min_groups):
    g={};proof=[]
    for s,p in records.items():
        signs={v for r,t,v in p.claims if r==role and t==target}
        if signs:g.setdefault(p.group,set()).update(signs);proof.append((p.group,s,p.digest()))
    pos=tuple(sorted(k for k,v in g.items() if v=={1}));neg=tuple(sorted(k for k,v in g.items() if v=={-1}));mixed=tuple(sorted(k for k,v in g.items() if v=={-1,1}))
    status='conflict' if pos and neg else 'positive' if len(pos)>=min_groups else 'negative' if len(neg)>=min_groups else 'insufficient'
    return status,pos,neg,mixed,tuple(sorted(proof))
class IndependentEvidenceOwner:
    def __init__(self,atlas,packets=(),*,min_groups=2):
        if type(atlas)is not RelationAtlas or type(min_groups)is not int or not 1<=min_groups<=64:raise ValueError('bounded evidence policy')
        self._atlas=atlas;self._min_groups=min_groups;self._lock=RLock();self._packets={};self._subjects={};self._retired=set();self._epoch={}
        for p in packets:
            self._validate(p)
            if p.source in self._packets:raise ValueError('distinct observed source')
            self._packets[p.source]=p;self._subjects.setdefault(p.subject,{})[p.source]=p
        aggregate=[self._aggregate(s,rows,0) for s,rows in sorted(self._subjects.items())];self.typed=TypedRelationComposition(atlas,aggregate,prepared_prefix=True,split_fallback=True,shard_fallback=True);self._ledger=sha256(repr((atlas.pin,min_groups,tuple(sorted((s,p.digest())for s,p in self._packets.items())))).encode()).hexdigest();self._typed_pin=self.typed.pin();self._pin=self._mix(self._ledger,self._typed_pin)
    @property
    def atlas(self):return self._atlas
    @property
    def min_groups(self):return self._min_groups
    def _validate(self,p):
        if type(p)is not EvidencePacket or p!=EvidencePacket.observe(p.source,p.group,p.subject,p.raw_pin,p.claims) or p.subject not in self.atlas.index or any(t not in self.atlas.index or r+':+' not in self.atlas._roles or r+':-' not in self.atlas._roles for r,t,sign in p.claims):raise ValueError('observed evidence atlas qualification')
    def _mix(self,l,t):return sha256(repr((l,t)).encode()).hexdigest()
    def pin(self):
        with self._lock:return self._pin
    def _current(self,p):return p==self._pin and self.typed.pin()==self._typed_pin
    def _aggregate(self,subject,rows,epoch):
        propositions=sorted({(r,t)for p in rows.values() for r,t,_ in p.claims});edges=[]
        for r,t in propositions:
            status,*_=_votes(rows,r,t,self.min_groups)
            if status in ('positive','negative'):edges.append((r+(':+' if status=='positive' else ':-'),t))
        raw=sha256(repr(('grouped-observed-evidence-v1',subject,epoch,self.min_groups,tuple(sorted((s,p.digest())for s,p in rows.items())))).encode()).hexdigest()
        return RelationSource.observe(subject,raw,edges)
    def _change(self,subject,rows,packet,action):
        epoch=self._epoch.get(subject,0)+1;aggregate=self._aggregate(subject,rows,epoch);old=self.typed._sources.get(subject)
        ledger=sha256(repr((self._ledger,action,packet.source,packet.digest(),epoch)).encode()).hexdigest()
        # Validate/commit typed subject first. If it refuses, evidence ledger
        # and epoch remain unchanged. No direct writes into typed memory.
        if old is None:t=self.typed.admit_source(aggregate,expected_pin=self._typed_pin)
        else:t=self.typed.replace_source(aggregate,expected_pin=self._typed_pin,expected_source=old.digest())
        self._subjects[subject]=rows;self._epoch[subject]=epoch
        if action=='add':self._packets[packet.source]=packet
        else:del self._packets[packet.source];self._retired.add(packet.source)
        self._ledger=ledger;self._typed_pin=t;self._pin=self._mix(ledger,t);return self._pin
    def add(self,packet,*,expected_pin):
        with self._lock,self.typed._lock:
            self._validate(packet)
            if not self._current(expected_pin) or packet.source in self._packets or packet.source in self._retired:raise ValueError('new current observed source required')
            rows=dict(self._subjects.get(packet.subject,{}));rows[packet.source]=packet;return self._change(packet.subject,rows,packet,'add')
    def withdraw(self,source,*,expected_pin,expected_source):
        with self._lock,self.typed._lock:
            p=self._packets.get(source)
            if not self._current(expected_pin) or p is None or p.digest()!=expected_source:raise ValueError('current observed source required')
            rows=dict(self._subjects[p.subject]);del rows[source];return self._change(p.subject,rows,p,'withdraw')
    def query(self,subject,role,target,*,expected_pin):
        with self._lock,self.typed._lock:
            if not self._current(expected_pin):return None
            if subject not in self.atlas.index or target not in self.atlas.index or role+':+' not in self.atlas._roles or role+':-' not in self.atlas._roles:raise ValueError('bounded known proposition')
            rows=self._subjects.get(subject,{});status,pos,neg,mixed,proof=_votes(rows,role,target,self.min_groups);w=None
            if status in ('positive','negative'):
                x=self.typed.query(subject,(role+(':+' if status=='positive' else ':-'),),expected_pin=self._typed_pin,frontier_limit=256)
                if x is not None and x.status=='complete-observed-inventory' and (subject,target) in x.paths and self.typed.verify(x,expected_pin=self._typed_pin,frontier_limit=256):w=x
            return EvidenceReceipt(expected_pin,subject,role,target,status,pos,neg,mixed,proof,w)
    def verify(self,r,*,expected_pin):
        return type(r)is EvidenceReceipt and not r.execution_permitted and r.owner_pin==expected_pin and self.query(r.subject,r.role,r.target,expected_pin=expected_pin)==r
