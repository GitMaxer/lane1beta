"""Fixed research-only compact M codec contract, independent of shared TYPES."""
from dataclasses import dataclass,field
from hashlib import sha256
from collections import defaultdict
from types import MappingProxyType
from ..hkb.contract import encode,require,name
from ..hkb.superposition import Slot
from ..hkb.compact_hybrid import CompactPage,MODES,_wire
from ..hkb.fast_budget_pages import LayoutCache,allocate_fast
from ..hkb.budget_pages import _bucket,_entry,_geometry,CAP
from ..hkb.affine_capacity import _valid_key
from ..purple_hkb_delta_issuance_jan01.directory import records,descriptor

def digest(x):return sha256(encode(x)).hexdigest()

@dataclass(frozen=True)
class CodecPolicy:
    predicates:tuple
    seed:int
    representation:str='compact'
    locality:str='sticky'
    layout_budget:int=1<<24
    column_cache_budget:int=8<<20
    decision_cache_budget:int=1<<20
    def __post_init__(self):
        require(type(self.predicates)is tuple and 0<len(self.predicates)<=32 and tuple(sorted(set(self.predicates)))==self.predicates and all(type(p)is str and name(p)==p for p in self.predicates),'explicit predicate policy')
        require(type(self.seed)is int and 0<=self.seed<2**32 and type(self.layout_budget)is int and 0<self.layout_budget<=2**31,'fixed structural policy')
        require(all(type(x)is int and 0<=x<=1<<26 for x in (self.column_cache_budget,self.decision_cache_budget)),'bounded geometry caches')
        require((self.representation=='compact' and self.locality in ('sticky','context')) or (self.representation=='flat' and self.locality=='direct'),'fixed codec policy')
    def wire(self):return (self.predicates,self.seed,self.representation,self.locality,self.layout_budget,self.column_cache_budget,self.decision_cache_budget)

def valid_slot(s):
    return type(s)is Slot and _valid_key(s.key) and type(s.mask)is int and 0<s.mask<1<<64 and type(s.proof)is str and len(s.proof)==64 and all(c in '0123456789abcdef'for c in s.proof)
def facets(slots):return sum(s.mask.bit_count()for s in slots)
def shape(slots):return tuple((s.key,s.mask)for s in slots)
def domain(s,policy):return _bucket(s)+(s.key[1],) if policy.locality=='context' else _bucket(s)
def raw_cost(slots,width,geo):return 8*width+len(encode(_entry(slots,width,geo)))+1

def page_valid(p,owner,policy):
    """Fixed bounded numeric codec envelope, exact payload seal.
    Factual content is separately verified by sole source issuance.
    """
    try:
        if not (type(p)is CompactPage and p.owner is owner and type(p.width)is int and p.width in (256,512)
                and p.seed==policy.seed and type(p.seed)is int and type(p.geo)is str
                and type(p.mode)is int and p.mode in MODES and type(p.payload)is bytes
                and type(p.slots)is tuple and bool(p.slots) and all(valid_slot(s)for s in p.slots)
                and len(set(s.key for s in p.slots))==len(p.slots)
                and 0<4*facets(p.slots)<=p.width):return False
        if policy.representation=='flat':
            if p.geo!='flat' or p.width!=256 or len(p.slots)!=1:return False
        else:
            if p.geo not in ('bound','hybrid')or len({domain(s,policy)for s in p.slots})!=1:return False
        # The largest residual codec stores float32 + bitmap + float64 per
        # numeric coordinate. A hard independent bound rejects oversized
        # malformations before decode/decompression.
        if len(p.payload)>13*p.width+256:return False
        return p._validated==p.seal==sha256(_wire(p.owner,p.slots,p.width,p.seed,p.geo,p.mode,p.payload)).hexdigest()
    except (ValueError,TypeError,AttributeError,OverflowError):return False

def header(owner,policy,pages):
    # Single carrier, one compact payload per page. Index is reconstructible
    # from this ordered directory; Python index heap is measured separately.
    # The per-page seal already binds the exact payload digest, so
    # serialized metadata need not repeat that digest. Direct flat records
    # share fixed width/geometry/seed from policy rather than paying a full
    # page envelope per address; this strengthens the storage control.
    if policy.representation=='flat':
        rows=[(p.slots[0].key,hex(p.slots[0].mask),p.slots[0].proof,p.mode,p.seal)for p in pages]
    else:
        rows=[(p.width,p.geo,p.mode,[(s.key,hex(s.mask),s.proof)for s in p.slots],p.seal)for p in pages]
    return ['hkb.sole-compact-m.v2',owner._owner.namespace,policy.wire(),rows]

@dataclass(frozen=True)
class CompactM:
    owner:object
    policy:CodecPolicy
    epoch:int
    pages:tuple
    generation:str
    _index:object=field(repr=False,compare=False)
    _layout_cache:object=field(default=None,repr=False,compare=False)
    stats:object=field(default=None,repr=False,compare=False)
    @property
    def predicates(self):return self.policy.predicates
    @property
    def seed(self):return self.policy.seed
    def current(self):
        try:return self.owner._atlas.epoch==self.epoch
        except AttributeError:return False
    def content_current(self):
        try:
            if type(self.policy)is not CodecPolicy or type(self.pages)is not tuple or type(self.epoch)is not int:return False
            if len({id(p)for p in self.pages})!=len(self.pages)or not all(page_valid(p,self.owner,self.policy)for p in self.pages):return False
            index={s.key:i for i,p in enumerate(self.pages)for s in p.slots}
            return len(index)==sum(len(p.slots)for p in self.pages)and dict(self._index)==index and self.generation==digest(header(self.owner,self.policy,self.pages))
        except (ValueError,TypeError,AttributeError,OverflowError):return False
    def allocation(self):
        payload=sum(len(p.payload)for p in self.pages);directory=len(encode(header(self.owner,self.policy,self.pages)));generation=len(self.generation)+8
        return dict(payload=payload,directory=directory,generation_and_epoch=generation,total=payload+directory+generation,pages=len(self.pages),slots=len(self._index))
    @classmethod
    def assemble(cls,owner,policy,epoch,pages,cache=None,stats=None):
        require(type(policy)is CodecPolicy and type(pages)is tuple and type(epoch)is int and all(page_valid(p,owner,policy)for p in pages),'explicit M envelope')
        index=MappingProxyType({s.key:i for i,p in enumerate(pages)for s in p.slots})
        result=cls(owner,policy,epoch,pages,digest(header(owner,policy,pages)),index,cache,MappingProxyType(dict(stats or {})))
        require(result.content_current(),'malformed compact M')
        return result

def materialize(owner,policy,root,prior=None,*,rebuild=False):
    """No source authority here: build candidate from authoritative descriptors.
    No raw M allocation, only temporary vectors during CompactPage.capture.
    """
    epoch=owner._atlas.epoch;expected=records(root)
    slots={k:Slot(k,int(v[0],16),v[1]) for k,v in expected.items()}
    require(all(valid_slot(s)for s in slots.values()),'malformed source directory')
    if prior is not None:
        require(type(prior)is CompactM and prior.owner is owner and prior.policy==policy and prior.content_current(),'altered prior M')
    old=prior if not rebuild else None
    kept=[];fixed=[];changed=defaultdict(list);cache=None
    if policy.representation=='flat':
        previous={p.slots[0].key:p for p in old.pages}if old else {}
        for k,s in sorted(slots.items()):
            p=previous.get(k)
            if p and p.slots==(s,):kept.append(p)
            else:fixed.append(((s,),256,'flat'))
        plan=tuple(fixed)
    else:
        cache=old._layout_cache if old else LayoutCache(owner._owner.namespace,policy.seed,column_budget=policy.column_cache_budget,decision_budget=policy.decision_cache_budget)
        if cache is None:cache=LayoutCache(owner._owner.namespace,policy.seed,column_budget=policy.column_cache_budget,decision_budget=policy.decision_cache_budget)
        require(type(cache)is LayoutCache and cache.seed==policy.seed and cache.namespace==owner._owner.namespace and cache.column_budget==policy.column_cache_budget and cache.decision_budget==policy.decision_cache_budget,'foreign planner geometry cache')
        claimed=set()
        if old:
            for i,p in enumerate(old.pages):
                surviving=tuple(slots[s.key]for s in p.slots if s.key in slots)
                claimed.update(s.key for s in surviving)
                if not surviving:continue
                if surviving==p.slots:kept.append(p);continue
                if shape(surviving)==shape(p.slots):fixed.append((surviving,p.width,p.geo));continue
                n=facets(surviving)
                if 4*n<=p.width and (len(surviving)==1 or 4*n<=p.width*CAP)and _geometry(shape(surviving),policy.seed,p.width,p.geo)is not None:
                    fixed.append((surviving,p.width,p.geo))
                else:changed[domain(surviving[0],policy)+('repair',str(i))].extend(surviving)
        for k,s in sorted(slots.items()):
            if k not in claimed:changed[domain(s,policy)+('new',)].append(s)
        remain=policy.layout_budget-sum(raw_cost(p.slots,p.width,p.geo)for p in kept)-sum(raw_cost(*v)for v in fixed)
        require(remain>=0,'structural layout budget')
        plan=tuple(fixed)+tuple((c.slots,c.width,c.mode)for c in allocate_fast(changed,policy.seed,remain,'memory',cache))
    reused=len(kept);checks=0
    for ss,width,geo in plan:
        p=CompactPage.capture(owner,ss,width,policy.seed,geo);checks+=len(ss)
        require(p is not None,'compact codec source acquisition failed');kept.append(p)
    pages=tuple(sorted(kept,key=lambda p:min(s.key for s in p.slots)))
    require(owner._atlas.epoch==epoch,'concurrent geometry build')
    return CompactM.assemble(owner,policy,epoch,pages,cache,dict(source_checks=checks,planned=len(plan),reused=reused,descriptors=len(slots)))
