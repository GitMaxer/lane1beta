"""M152 qualified composition of 64D word cues and independent physical pair.

Corpus M supplies distributed context, not a decoded label. Observed
SUPPORT association is verified against exact physical source frames.
Candidate sets remain hypotheses, not permission to drive a field until
an independently observed physical pair corroborates one domain.
Both current source generations are required.
"""
from dataclasses import dataclass
from hashlib import sha256
from threading import RLock
import numpy as np
import torch
from .corpus_context_bank import ContextBank,_digest_array
from .prepared_physical_domains import DomainAuthority
from .physical_domain_inventory import DomainReceipt
from .widened_dendrite import WidenedDendrite
from .live_field_lease import LiveLease
from .live_field_rebind import replace_field

from .context_composer import Phrase,ContextComposer

@dataclass(frozen=True)
class RichPin:
    context:str
    domain:object
    support:str
    coordinate:str
    generation:int

@dataclass(frozen=True)
class RichCandidates:
    pin:RichPin
    phrase:Phrase
    policy:tuple
    support:float
    candidates:tuple # (domain,mass,exact observed association proofs)

class CompositionalAuthority:
    def __init__(self,composer,domains,observations):
        if type(composer)is not ContextComposer or type(domains)is not DomainAuthority:raise ValueError('trusted current authorities')
        self.composer=composer;self.domains=domains;self._lock=RLock()
        # Copy immutable observed source frames and actual sequence cues.
        if len(observations)>4096:raise ValueError('bounded observations')
        self._observations=tuple((source,np.array(x,copy=True),np.array(y,copy=True),np.array(cues,copy=True)) for source,x,y,cues in observations)
        if len({v[0] for v in self._observations})!=len(self._observations):raise ValueError('unique witnessed physical observations')
        self._generation=0;self._issued={};self._prepare()
    def _prepare(self):
        cp=self.composer.pin();dp=self.domains.pin();rows=[];fields=[]
        for source,x,y,cues in self._observations:
            witness=self.domains.witness(source,x,y,expected_pin=dp)
            if witness is None:continue
            z=self.composer.compose(cues,expected_pin=cp)
            if z is None:continue
            r,f=z;rows.append((witness.domain,sha256(repr((source,witness.digest(),r)).encode()).hexdigest()));fields.append(f)
        if cp!=self.composer.pin() or dp!=self.domains.pin():raise ValueError('source changed during prepare')
        self._issued.clear();self._rows=tuple(rows);self._matrix=np.stack(fields) if fields else None;self._pin=RichPin(cp,dp,sha256(repr(self._rows).encode()).hexdigest(),self.composer.coordinate_pin,self._generation)
    def pin(self):
        with self._lock:return self._pin
    def current(self,p):
        return p==self._pin and p.context==self.composer.pin() and p.domain==self.domains.pin()
    def refresh(self,*,expected_pin):
        with self._lock:
            if expected_pin!=self._pin or self.current(expected_pin):raise ValueError('explicit changed current source generation required')
            self._generation+=1;self._prepare();return self._pin
    def query(self,cues,*,expected_pin,min_support,temp=.05,max_candidates=3):
        with self._lock:
            if not self.current(expected_pin) or self._matrix is None:return None
            if not np.isfinite(min_support) or not -1<=min_support<=1 or not np.isfinite(temp) or not .001<=temp<=1 or not 1<=max_candidates<=8:raise ValueError('bounded candidate policy')
            z=self.composer.compose(cues,expected_pin=expected_pin.context)
            if z is None:return None
            r,f=z;v=self._matrix@f;top=float(np.clip(v.max(),-1.,1.))
            if top<min_support:return None
            w=np.exp((v-v.max())/temp);mass={}
            for (d,proof),ww in zip(self._rows,w):mass[d]=mass.get(d,0.)+float(ww)
            total=sum(mass.values());c=tuple((d,m/total,tuple(p for dd,p in self._rows if dd==d)) for d,m in sorted(mass.items(),key=lambda z:(-z[1],z[0]))[:max_candidates])
            if not self.current(expected_pin):return None
            candidate=RichCandidates(expected_pin,r,(float(min_support),float(temp),max_candidates),top,c)
            key=(r.cue_pin,candidate.policy)
            if len(self._issued)>=1024 and key not in self._issued:self._issued.pop(next(iter(self._issued)))
            self._issued[key]=candidate
            return candidate
    def qualify(self,q,cues,receipt,x,y,*,expected_pin):
        with self._lock:
            if type(q)is not RichCandidates or type(receipt)is not DomainReceipt or q.pin!=expected_pin or not self.current(expected_pin):return None
            fresh=self.query(cues,expected_pin=expected_pin,min_support=q.policy[0],temp=q.policy[1],max_candidates=q.policy[2])
            if fresh!=q or not any(d==receipt.domain and bool(proof) for d,m,proof in q.candidates):return None
            field=self.domains.resolve(receipt,x,y,expected_pin=expected_pin.domain,expected_receipt=receipt.digest())
            return field if self.current(expected_pin) else None
    def qualify_prepared(self,q,cues,receipt,x,y,*,expected_pin):
        """Exact cached nomination under both trusted current generations.
        Caller cannot substitute a candidate/phrase: only an object equal
        to one previously minted here for the exact cue and policy passes.
        Current physical pair is still independently revalidated.
        """
        with self._lock:
            if type(q)is not RichCandidates or type(receipt)is not DomainReceipt or q.pin!=expected_pin or not self.current(expected_pin):return None
            try:a=np.asarray(cues,dtype=np.float64)
            except (TypeError,ValueError):return None
            if a.ndim!=2 or a.shape[1]!=64 or not np.isfinite(a).all() or _digest_array(a)!=q.phrase.cue_pin:return None
            cached=self._issued.get((q.phrase.cue_pin,q.policy))
            if cached is None:return self.qualify(q,cues,receipt,x,y,expected_pin=expected_pin)
            if cached!=q or not any(d==receipt.domain and bool(proof) for d,m,proof in q.candidates):return None
            f=self.domains.resolve(receipt,x,y,expected_pin=expected_pin.domain,expected_receipt=receipt.digest())
            return f if self.current(expected_pin) else None

@dataclass
class CompositionalLease:
    physical:LiveLease
    authority:CompositionalAuthority
    candidate:RichCandidates
    def close(self):return self.physical.close()
    def enforce(self,cues,x,y):
        l=self.physical
        if not l.active:return False
        f=self.authority.qualify(self.candidate,cues,l.receipt,x,y,expected_pin=self.candidate.pin)
        if f is None:self.close();return False
        if any(c.dendrite is not d for c,d in zip(l.columns,l.active_owners)):raise ValueError('changed physical owner')
        return True
    def refresh(self,candidate,cues,receipt,x,y,*,gain):
        l=self.physical
        if not l.active:return False
        if self.authority.current(self.candidate.pin):raise ValueError('source generation has not changed')
        if type(candidate)is not RichCandidates or type(receipt)is not DomainReceipt or receipt.pair_pin!=l.receipt.pair_pin or receipt.domain!=l.receipt.domain or candidate.phrase.cue_pin!=self.candidate.phrase.cue_pin or candidate.policy!=self.candidate.policy:
            self.close();return False
        f=self.authority.qualify(candidate,cues,receipt,x,y,expected_pin=candidate.pin)
        if f is None:self.close();return False
        if not replace_field(l,f,gain):return False
        l.receipt=receipt;self.candidate=candidate;return True

def begin_compositional(columns,authority,candidate,cues,receipt,x,y,*,seed,gain,pretrained=None):
    if type(authority)is not CompositionalAuthority or type(candidate)is not RichCandidates:return None
    f=authority.qualify(candidate,cues,receipt,x,y,expected_pin=candidate.pin)
    if f is None or len(f) not in (256,512) or np.linalg.norm(f)<=1e-12:return None
    columns=tuple(columns);stock=tuple(c.dendrite for c in columns)
    if not columns:return None
    staged=tuple(WidenedDendrite(d,torch.as_tensor(f,dtype=d.w_syn.dtype),seed=seed+i,gain=gain,pretrained=None if pretrained is None else pretrained[i]) for i,d in enumerate(stock))
    if not authority.current(candidate.pin):return None
    for c,w in zip(columns,staged):c.dendrite=w
    return CompositionalLease(LiveLease(columns,stock,staged,receipt),authority,candidate)
