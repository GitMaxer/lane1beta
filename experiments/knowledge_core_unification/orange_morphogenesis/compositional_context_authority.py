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

@dataclass(frozen=True)
class Phrase:
    context_pin:str
    cue_pin:str
    coordinate_pin:str
    word_receipts:tuple
    field_pin:str

class ContextComposer:
    def __init__(self,bank,weights,*,width=None,block_size=None,prepared=False):
        if type(bank)is not ContextBank:raise ValueError('current corpus authority')
        self.bank=bank;self._weights=np.array(weights,dtype=np.float64,copy=True)
        if self._weights.shape!=(bank.n,) or not np.isfinite(self._weights).all() or np.any((self._weights<=0)|(self._weights>8)):raise ValueError('bounded frozen context weights')
        self.width=bank.projection_width() if width is None else width
        self.block_size=block_size;self.prepared=bool(prepared)
        if type(self.width)is not int or not 1<=self.width<=bank.projection_width() or (block_size is not None and (type(block_size)is not int or block_size<1 or self.width%block_size)):raise ValueError('bounded nested context width')
        self._weights.setflags(write=False);self.coordinate_pin=sha256((_digest_array(self._weights)+repr((self.width,self.block_size))).encode()).hexdigest();self._lock=RLock();self._cache={};self._pin=bank.pin()
    def pin(self):return self.bank.pin()
    def compose(self,cues,*,expected_pin):
        with self._lock:
            p=self.bank.pin()
            if p!=expected_pin:return None
            try:a=np.asarray(cues,dtype=np.float64)
            except (TypeError,ValueError):return None
            if a.ndim!=2 or a.shape[1]!=64 or not 1<=len(a)<=32 or not np.isfinite(a).all() or np.any(np.linalg.norm(a,axis=1)<1e-12):return None
            if self._pin!=p:self._cache.clear();self._pin=p
            cuepin=_digest_array(a)
            if cuepin in self._cache:
                r,v=self._cache[cuepin];return r,v.copy()
            fields=[];receipts=[]
            for row in a:
                q=(self.bank.admit_prepared if self.prepared else self.bank.admit)(row,expected_pin=p);receipts.append(q)
                if q is None:continue
                v=(self.bank.resolve_prefix_prepared if self.prepared else self.bank.resolve_prefix)(q,row,self.width,expected_pin=p)
                if v is None:return None
                if self.block_size is None:
                    norm=float(np.linalg.norm(v))
                    if norm<=1e-12:continue
                    fields.append(self._weights[q.row]*v/norm)
                else:
                    # Each block is its own fixed word contribution.
                    # Extending width cannot rescale earlier word blocks.
                    z=v.reshape(-1,self.block_size);norms=np.linalg.norm(z,axis=1,keepdims=True)
                    fields.append((self._weights[q.row]*z/np.maximum(norms,1e-12)).reshape(-1))
            if not fields or self.bank.pin()!=p:return None
            field=np.sum(fields,axis=0);norm=float(np.linalg.norm(field))
            if norm<=1e-12:return None
            field=field/norm;r=Phrase(p,cuepin,self.coordinate_pin,tuple(receipts),_digest_array(field))
            if len(self._cache)>=4096:self._cache.clear()
            self._cache[cuepin]=(r,field.copy());return r,field
    def resolve(self,r,cues,*,expected_pin):
        q=self.compose(cues,expected_pin=expected_pin)
        return q[1] if q is not None and type(r)is Phrase and q[0]==r else None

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
