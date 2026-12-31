"""Bounded candidate scope memory from externally typed paired source receipts."""
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import numpy as np
from ..purple_vsa2_source_binding_p103.binding import bipolar,sequence,token_ids,MAX_ROWS

def digest(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def insertion(plain,marked):
    """Match unique terminal insertion before an unchanged final token.
    Repeated tokens can make placement ambiguous; refuse instead of guessing.
    """
    a,b=token_ids(plain),token_ids(marked)
    if len(b)<=len(a) or len(a)<2:return None
    n=len(b)-len(a)
    # Match the raw strings with the inserted span removed, not role labels.
    matches=[(b[k:k+n],a[k:]) for k in range(1,len(a))
             if a[:k]==b[:k] and a[k:]==b[k+n:] and len(a[k:])==1]
    return matches[0] if len(matches)==1 else None


@dataclass(frozen=True)
class Witness:
    source: str
    group: str
    plain: tuple
    marked: tuple
    label: str
    revision: int=0

    def __post_init__(self):
        if (any(type(x) is not str or not x or len(x)>256 for x in (self.source,self.group,self.label))
                or type(self.revision) is not int or not 0<=self.revision<2**53
                or any(type(v) is not tuple or not 1<=len(v)<=512 or
                       any(type(i) is not int or not 0<=i<=50256 for i in v)
                       for v in (self.plain,self.marked))):
            raise ValueError("immutable bounded external witness")

    @property
    def receipt(self):
        return digest((self.source,self.group,self.plain,self.marked,self.label,self.revision))

    @property
    def raw(self):
        return digest((self.plain,self.marked))


@dataclass(frozen=True)
class ScopeRead:
    status: str
    candidate: str | None
    marker: tuple | None
    groups: tuple
    scores: tuple
    memory: str
    theta: str
    @property
    def execution_permitted(self):return False
    @property
    def fact_authority(self):return False


@dataclass(frozen=True)
class Theta:
    width: int
    seed: int
    labels: tuple

    def __post_init__(self):
        if (type(self.width) is not int or self.width not in (64,256,512) or type(self.seed) is not int or not 0<=self.seed<2**32
                or type(self.labels) is not tuple or not 1<=len(self.labels)<=64
                or any(type(x) is not str or not 1<=len(x)<=256 for x in self.labels)
                or tuple(sorted(set(self.labels)))!=self.labels):
            raise ValueError("fixed scope codebook")
    @property
    def digest(self):return digest((self.width,self.seed,self.labels))
    def code(self,label):
        if type(label) is not str or label not in self.labels:raise ValueError("declared scope required")
        return bipolar(("scope",self.seed,label),self.width)
    def marker(self,pattern,suffix):
        pattern,suffix=token_ids(pattern),token_ids(suffix)
        if len(suffix)!=1:raise ValueError("terminal token required")
        v=bipolar(("terminal",self.seed,suffix),self.width)*sequence(pattern,self.width,self.seed)
        # Normalize; zero coordinate possible for multi-token ordered sum.
        n=np.linalg.norm(v)
        if n<1e-12:raise ValueError("zero marker")
        return v/n


@dataclass(frozen=True)
class Memory:
    theta: Theta
    # Active witnesses and their tombstoned raw receipts; no output-token table.
    active: tuple=()
    history: tuple=()
    retired: tuple=()

    def __post_init__(self):
        if type(self.theta) is not Theta or type(self.active) is not tuple or len(self.active)>MAX_ROWS or any(type(w) is not Witness or w.label not in self.theta.labels for w in self.active):
            raise ValueError("bounded immutable observed scope state required")
        if len({w.source for w in self.active})!=len(self.active) or len({w.group for w in self.active})!=len(self.active):
            raise ValueError("duplicate source or group")
        def hex64(x):return type(x) is str and len(x)==64 and all(c in '0123456789abcdef' for c in x)
        if type(self.history) is not tuple or len(self.history)>2*MAX_ROWS or any(not hex64(v) for v in self.history) or not {w.raw for w in self.active}<=set(self.history):
            raise ValueError("immutable source history required")
        if type(self.retired) is not tuple or len(self.retired)>MAX_ROWS or any(type(v) is not tuple or len(v)!=3 or type(v[0]) is not str or type(v[1]) is not str or type(v[2]) is not int or not 0<=v[2]<2**53 for v in self.retired):
            raise ValueError("bounded immutable retirement history required")
        if {s for s,_,_ in self.retired}&{w.source for w in self.active} or {g for _,g,_ in self.retired}&{w.group for w in self.active}:
            raise ValueError("retired source or group")

    @property
    def digest(self):
        h=sha256(digest((self.theta.digest,tuple(w.receipt for w in self.active),self.history,self.retired)).encode())
        h.update(self.signal().astype("<f8").tobytes())
        return h.hexdigest()

    def acquire(self,w,expected_prior=None):
        if expected_prior is not None and (type(expected_prior) is not int or not 0<=expected_prior<2**53):
            raise ValueError("exact prior revision required")
        if type(w) is not Witness or type(w.revision) is not int or w.revision<0 or not w.source or not w.group or w.label not in self.theta.labels:
            raise ValueError("typed witness")
        if insertion(w.plain,w.marked) is None:raise ValueError("unique terminal contrast required")
        if any(s==w.source or g==w.group for s,g,_ in self.retired):
            raise ValueError("revoked source/group")
        records={r.source:r for r in self.active}
        previous=records.get(w.source)
        if previous==w:
            if expected_prior not in (None,w.revision):raise ValueError("revision")
            return self
        if w.raw in self.history and (previous is None or w.raw!=previous.raw):
            raise ValueError("duplicate observation pair")
        if previous is None:
            if expected_prior is not None or w.revision!=0:raise ValueError("new witness revision")
        elif expected_prior!=previous.revision or w.revision!=previous.revision+1 or w.group!=previous.group:
            raise ValueError("stale revision")
        # A family cannot masquerade as independent support through aliases.
        if any(r.group==w.group and r.source!=w.source for r in self.active):
            raise ValueError("duplicate source family")
        records[w.source]=w
        if len(records)>MAX_ROWS or len(set(self.history)|{w.raw})>2*MAX_ROWS:
            raise ValueError("scope witness budget")
        return Memory(self.theta,tuple(records[k] for k in sorted(records)),tuple(sorted(set(self.history)|{w.raw})),self.retired)

    def revoke(self,source,revision):
        if type(source) is not str or not 1<=len(source)<=256 or type(revision) is not int or not 0<=revision<2**53:
            raise ValueError("exact revocation receipt required")
        old=next((x for x in self.active if x.source==source),None)
        if old is None or old.revision!=revision or len(self.retired)>=MAX_ROWS:raise ValueError("stale revocation or budget")
        return Memory(self.theta,tuple(x for x in self.active if x.source!=source),self.history,
                      tuple(sorted((*self.retired,(old.source,old.group,old.revision)))) )

    def supports(self):
        out={}
        for w in self.active:
            key=insertion(w.plain,w.marked)
            out.setdefault(key,{}).setdefault(w.label,set()).add(w.group)
        return out

    def signal(self,addresses=None):
        z=np.zeros(self.theta.width)
        # one association per qualified distinct marker; support count does
        # not magnify a repeatedly observed concept.
        for (marker,suffix),labels in self.supports().items():
            if addresses is not None and (marker,suffix) not in addresses:continue
            if len(labels)!=1:continue
            label,groups=next(iter(labels.items()))
            if len(groups)>=2:
                z+=self.theta.marker(marker,suffix)*self.theta.code(label)
        return z

    def addresses(self):
        return tuple(sorted(key for key,labels in self.supports().items()
                            if len(labels)==1 and len(next(iter(labels.values())))>=2))

    def design(self,addresses):
        # All candidate labels for each address, no witnessed label value.
        return np.column_stack([self.theta.marker(marker,suffix)*self.theta.code(label)
                                for marker,suffix in addresses for label in self.theta.labels])

    def joint_coefficients(self,addresses=None):
        addresses=self.addresses() if addresses is None else tuple(addresses)
        if not addresses:return {},0.
        a=self.design(addresses)
        signal=self.signal(addresses)
        x,_,rank,s=np.linalg.lstsq(a,signal,rcond=1e-12)
        if rank!=a.shape[1] or s[-1]<=0 or s[0]>32*s[-1] or np.max(np.abs(a@x-signal))>1e-10:
            return None,float("inf")
        blocks=x.reshape(len(addresses),len(self.theta.labels))
        if (not np.isfinite(blocks).all() or np.max(np.abs(blocks.sum(1)-1))>1e-9
                or np.max(np.abs(blocks-np.rint(blocks)))>1e-9 or np.min(blocks)<-1e-9
                or np.max(blocks)>1+1e-9):
            return None,float(s[0]/s[-1])
        return dict(zip(addresses,blocks,strict=True)),float(s[0]/s[-1])

    def read(self,tokens,*,min_margin=.05,joint=False,partition=None):
        tokens=token_ids(tokens)
        if type(min_margin) not in (int,float) or not math.isfinite(min_margin) or not 0<=min_margin<=512 or type(joint) is not bool or (partition is not None and (type(partition) is not ScopePages or not joint)):
            raise ValueError("explicit bounded scope read policy required")
        receipt=self.digest
        def finish(status,candidate=None,marker=None,groups=(),scores=()):
            return ScopeRead(status,candidate,marker,tuple(groups),tuple(scores),receipt,self.theta.digest)
        match=[]
        for (marker,suffix),labels in self.supports().items():
            tail=marker+suffix
            if len(tokens)>len(tail) and tokens[-len(tail):]==tail:
                match.append((marker,suffix,labels))
        if not match:return finish("unknown")
        if len(match)!=1:return finish("conflict")
        marker,suffix,labels=match[0]
        if len(labels)!=1:return finish("conflict",marker=marker)
        expected,gs=next(iter(labels.items()))
        groups=tuple(sorted(gs))
        if len(groups)<2:return finish("insufficient",marker=marker,groups=groups)
        q=self.theta.marker(marker,suffix)
        y=self.signal()*q
        # Direct unbinding uses the *current M* and fixed scope codebook.
        # Marker norm factor is constant across coordinates only in expectation;
        # compare scores with same trained marker, no hidden target value.
        if joint:
            addresses=None
            if partition is not None:
                if not partition.current(self):
                    return finish("stale_layout",marker=marker,groups=groups)
                addresses=next((page for page in partition.pages if (marker,suffix) in page),None)
                if addresses is None:return finish("interference",marker=marker,groups=groups)
            blocks,_=self.joint_coefficients(addresses)
            if blocks is None or (marker,suffix) not in blocks:
                return finish("interference",marker=marker,groups=groups)
            scores=tuple((label,float(z)) for label,z in zip(self.theta.labels,blocks[(marker,suffix)],strict=True))
        else:
            scores=tuple((label,float(y@self.theta.code(label))) for label in self.theta.labels)
        ranked=sorted(scores,key=lambda a:(-a[1],a[0]))
        if len(ranked)>1 and ranked[0][1]-ranked[1][1]<min_margin:
            return finish("ambiguous",marker=marker,groups=groups,scores=scores)
        if ranked[0][0]!=expected:
            return finish("interference",marker=marker,groups=groups,scores=scores)
        return finish("scope_candidate",expected,marker,groups,scores)


@dataclass(frozen=True)
class ScopePages:
    theta: str
    memory_digest: str
    pages: tuple
    generation: str

    @classmethod
    def build(cls,m,previous=None):
        active=set(m.addresses())
        def qualify(page):
            if not page:return False
            a=m.design(tuple(page))
            s=np.linalg.svd(a,compute_uv=False)
            return len(s)==a.shape[1] and s[-1]>1e-12 and s[0]<=32*s[-1]
        pages=[]
        if previous is not None:
            if previous.theta!=m.theta.digest:raise ValueError("fixed theta required")
            seen=set()
            for old in previous.pages:
                page=[i for i in old if i in active]
                if not page:continue
                if any(i in seen for i in page) or not qualify(page):
                    raise ValueError("invalid prior layout")
                seen.update(page);pages.append(page)
        else:
            seen=set()
        for address in sorted(active-seen):
            chosen=next((page for page in pages if qualify(page+[address])),None)
            if chosen is None:
                if not qualify([address]):raise ValueError("unqualified address")
                pages.append([address])
            else:chosen.append(address)
        frozen=tuple(tuple(page) for page in pages)
        h=sha256(digest((m.theta.digest,m.digest,frozen)).encode())
        for page in frozen:h.update(m.signal(page).astype("<f8").tobytes())
        return cls(m.theta.digest,m.digest,frozen,h.hexdigest())

    def current(self,m):
        if self.memory_digest!=m.digest or self.theta!=m.theta.digest:return False
        flat=[key for page in self.pages for key in page]
        if len(set(flat))!=len(flat) or set(flat)!=set(m.addresses()):return False
        h=sha256(digest((m.theta.digest,m.digest,self.pages)).encode())
        for page in self.pages:h.update(m.signal(page).astype("<f8").tobytes())
        return h.hexdigest()==self.generation

    def read(self,m,tokens):
        return m.read(tokens,joint=True,partition=self)

    def numeric_payload(self,m):
        return len(self.pages)*m.theta.width*8
