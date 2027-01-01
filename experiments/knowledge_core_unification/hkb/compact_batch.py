"""Generation-pinned compact read and tracked source-local invalidation.
Detached single-writer research; no persisted decoded fields or runtime hooks.
"""
from collections import OrderedDict,Counter,defaultdict
from dataclasses import dataclass,field
from hashlib import sha256
from types import MappingProxyType
import numpy as np
from .contract import encode,require
from .joint import factual
from .superposition import Slot,_probe,_field,values,LIMIT,TOL
from .hybrid_pages import HybridPage
from .fast_budget_pages import LayoutCache,allocate_fast
from .budget_pages import _bucket,_entry,_geometry,CAP
from .compact_hybrid import CompactPage,decode,_unpack,_scale,_count,_wire,_same,RAW
from .affine_capacity import _valid_key

def _digest(obj):return sha256(encode(obj)).hexdigest()
def _rawcost(slots,width,geo):return 8*width+len(encode(_entry(slots,width,geo)))+1
def _identity(p):return p.slots,p.width,p.geo
def _slotshape(slots):return tuple((s.key,s.mask) for s in slots)
def _field_map(slots,rows):
    out={};i=0
    for s in slots:
        j=i+4*s.mask.bit_count();f=_field(s,rows[i:j])
        if f is None:return None
        out[s.key]=f;i=j
    return out

class FactorCache:
    """LRU contains only A and its validated dual, both immutable bytes."""
    def __init__(self,budget):
        require(type(budget) is int and budget>=0,'factor cache byte limit')
        self.budget=budget;self.entries=OrderedDict();self.bytes=0;self.stats=Counter()
    def get(self,page):
        n=_count(page.slots);key=_digest([page.width,page.seed,page.geo,_slotshape(page.slots)])
        if key in self.entries:
            self.stats['hits']+=1;entry=self.entries.pop(key);self.entries[key]=entry
        else:
            self.stats['misses']+=1
            blank=HybridPage(page.slots,bytes(page.width*8),page.geo);a=blank.design(page.seed)
            if page.geo=='hybrid':a=a[n:,np.arange(4*n)%4!=3]
            u,s,v=np.linalg.svd(a,full_matrices=False)
            if s[-1]<=s[0]*1e-12:return None
            if (max(1.,s[0])/min(1.,s[-1]) if page.geo=='hybrid' else s[0]/s[-1])>LIMIT:return None
            dual=(v.T/s)@u.T
            if np.max(np.abs(dual@a-np.eye(a.shape[1])))>1e-10:return None
            cost=a.nbytes+dual.nbytes+64+16
            entry=(a.shape,a.astype('<f8').tobytes(),dual.astype('<f8').tobytes(),cost)
            if cost<=self.budget:
                while self.bytes+cost>self.budget:
                    self.bytes-=self.entries.popitem(last=False)[1][-1];self.stats['evictions']+=1
                self.entries[key]=entry;self.bytes+=cost
                self.stats['peak_bytes']=max(self.stats['peak_bytes'],self.bytes)
        shape,a,d,_=entry
        return np.frombuffer(a,'<f8').reshape(shape),np.frombuffer(d,'<f8').reshape(shape[::-1])
    def accounting(self):return dict(self.stats,bytes=self.bytes,entries=len(self.entries),budget=self.budget)

def factor_decode(page,cache):
    if page.geo=='flat' or cache is None:return decode(page.slots,page.width,page.seed,page.geo,page.mode,page.payload)
    fac=cache.get(page)
    if fac is None:return None
    a,dual=fac;n=_count(page.slots);k=0 if page.geo=='bound' else (6*n+7)//8
    bits=np.unpackbits(np.frombuffer(page.payload[:k],np.uint8),bitorder='little')
    if bits[6*n:].any():return None
    levels=bits[:6*n].reshape(-1,6)@np.array([1,2,4,8,16,32],dtype=np.uint8) if k else np.empty(0,np.uint8)
    x=_unpack(page.payload[k:],page.width-(n if k else 0),page.mode,_scale(page.width,n,page.geo))
    if x is None or not np.isfinite(x).all():return None
    y=dual@x
    if np.max(np.abs(a@y-x))>TOL:return None
    if page.geo=='hybrid':rows=np.column_stack((y.reshape(n,3),levels/63.)).ravel()
    else:
        rows=y.reshape(n,4);o=rows[:,3]*63;rounded=np.rint(o)
        if np.max(np.abs(o-rounded))>1e-6 or np.any(rounded<0) or np.any(rounded>63):return None
        rows[:,3]=rounded/63.;rows=rows.ravel()
    return _field_map(page.slots,rows)

class SourceTracker:
    """Captures authentic Change from the owned body; external writes fail closed.
    Single writer, never takes an externally supplied invalidation list.
    """
    def __init__(self,body):
        self.body=body;self.tip=self._tip();self._changes=();self.floor=self.tip;self._seal=self._journal_seal()
    def _tip(self):return self.body._atlas.epoch,len(self.body._journal)
    @property
    def changes(self):return self._changes
    def _journal_seal(self):return _digest([self.floor,self.tip,self._changes])
    def intact(self):return self.tip==self._tip() and self._seal==self._journal_seal()
    def _operation(self,method,*args,**kw):
        require(self.intact(),'untracked mutation')
        before=self.tip;change=method(*args,**kw);after=self._tip()
        step=0 if change.operation=='replay' else 1
        require(after==(before[0]+step,before[1]+step),'unexpected source journal advance')
        if step:
            self._changes=self._changes+((after,change.invalidated),);self.tip=after;self._seal=self._journal_seal()
        return change
    def write(self,packet,**kw):return self._operation(self.body.write,packet,**kw)
    def revoke(self,receipt):return self._operation(self.body.revoke,receipt)
    def affected(self,start):
        require(self.intact() and self.floor[0]<=start[0]<=self.tip[0] and start[0]-self.floor[0]==start[1]-self.floor[1],'untracked source generation')
        return {key for tip,charts in self.changes if tip[0]>start[0] for key in charts}
    def prune(self,through):
        # Caller may prune only after all of its dependent generations advanced.
        require(self.intact() and self.floor[0]<=through[0]<=self.tip[0] and through[0]-self.floor[0]==through[1]-self.floor[1],'invalid journal prune')
        self._changes=tuple((tip,charts)for tip,charts in self._changes if tip[0]>through[0]);self.floor=through;self._seal=self._journal_seal()

def _all_keys(body,predicates):
    for prefix in body._postings:
        pred,role=prefix[3:5]
        if pred in predicates:
            left,right=body.roles[pred]
            yield prefix+(right if role==left else left,)
def _chart_keys(body,chart):
    keys=set()
    for source in body._members.get(chart,()):
        row=body._active[source][1];left,right=body.roles[row.predicate]
        for prefix in body._keys(row):keys.add(prefix+(right if prefix[4]==left else left,))
    return keys

def _fetch(body,keys):
    slots=[]
    for key in sorted(keys):
        f=factual(body,_probe(key))
        if f.paired.rows:slots.append(Slot.from_facts(key,f))
    return slots

@dataclass(frozen=True)
class CompactGeneration:
    tracker:SourceTracker
    predicates:tuple
    seed:int
    raw_budget:int
    budget:int
    policy:str
    locality:str
    tip:tuple
    pages:tuple
    layout_modes:tuple
    generation:str
    _index:object=field(repr=False,compare=False)
    _layout_cache:object=field(repr=False,compare=False)
    _stats:object=field(repr=False,compare=False)
    _trusted:str=field(default='',init=False,repr=False,compare=False)

    @property
    def owner(self):return self.tracker.body
    def _manifest(self):return ['hkb.compact-generation.v1',self.owner._owner.namespace,self.predicates,self.seed,self.raw_budget,self.budget,self.policy,self.tip,[(p.seal,m)for p,m in zip(self.pages,self.layout_modes,strict=True)]]+([self.locality] if self.locality!='bucket' else [])
    def allocation(self):
        a=[p.allocation() for p in self.pages];idx=len(encode([(s.key,i)for i,p in enumerate(self.pages)for s in p.slots]))
        return dict(total=sum(x['total']for x in a)+len(encode(self._manifest()))+64+idx,payload=sum(x['payload']for x in a),page_bytes=sum(x['metadata']for x in a),manifest_bytes=len(encode(self._manifest()))+64,index_bytes=idx,pages=len(a),slots=sum(len(p.slots)for p in self.pages))
    def current(self):return self.tracker.intact() and self.tip==self.tracker.tip
    def intact(self,full=False):
        if self._trusted!=self.generation or self.generation!=_digest(self._manifest()):return False
        if full:
            return all(p.owner is self.owner and p._validated==p.seal==sha256(_wire(p.owner,p.slots,p.width,p.seed,p.geo,p.mode,p.payload)).hexdigest() for p in self.pages) and dict(self._index)=={s.key:i for i,p in enumerate(self.pages)for s in p.slots}
        return True
    @classmethod
    def acquire(cls,tracker,predicates,seed,raw_budget,budget,policy='compact',locality='bucket'):
        require(type(tracker) is SourceTracker and tracker.intact(),'tracked owner')
        require(locality in ('bucket','context','sticky') and policy in ('compact','flat','raw') and type(predicates) is tuple and len(predicates)>0 and all(p in tracker.body.roles for p in predicates),'policy')
        return cls._build(tracker,predicates,seed,raw_budget,budget,policy,locality,None)
    @classmethod
    def _build(cls,tracker,predicates,seed,raw_budget,budget,policy,locality,old):
        domain=lambda s: _bucket(s)+(s.key[1],) if locality=='context' else _bucket(s)
        body=tracker.body;tip=tracker.tip;require(tracker.intact(),'untracked source')
        if old is not None:require(old.intact(full=True),'altered old generation')
        cache=old._layout_cache if old else LayoutCache(body._owner.namespace,seed)
        prior=defaultdict(list)
        if old:
            for p,m in zip(old.pages,old.layout_modes,strict=True):prior[domain(p.slots[0])].append((p,m))
        if old is None:
            keys=set(_all_keys(body,predicates));scanned=len(keys);fetched=_fetch(body,keys);groups=defaultdict(list)
            for s in fetched:groups[domain(s)].append(s)
            affected=set(groups)
        else:
            charts={c for c in tracker.affected(old.tip) if c[3] in predicates};keys=set()
            for c in charts:keys.update(_chart_keys(body,c))
            scanned=len(keys);fetched=_fetch(body,keys);groups=defaultdict(list)
            affected={domain(s) for s in fetched}
            for bucket,prior_pages in prior.items():
                for p,m in prior_pages:
                    for s in p.slots:
                        if s.key[:4] in charts:affected.add(bucket)
            for bucket in affected:
                groups[bucket]=[s for p,m in prior.get(bucket,()) for s in p.slots if s.key[:4] not in charts]
            for s in fetched:groups[domain(s)].append(s)
        kept=[];fixed=[];changed={}
        for bucket,prior_pages in prior.items():
            if bucket not in affected:kept.extend(prior_pages)
        for bucket in affected:
            now=sorted(groups.get(bucket,()),key=lambda s:s.key);before=sorted([s for p,_ in prior.get(bucket,())for s in p.slots],key=lambda s:s.key)
            if not now:continue
            if _slotshape(now)==_slotshape(before):
                lookup={s.key:s for s in now}
                for p,m in prior[bucket]:
                    slots=tuple(lookup[s.key]for s in p.slots)
                    if slots==p.slots:kept.append((p,m))
                    else:fixed.append((slots,p.width,m))
            elif locality=='sticky' and prior.get(bucket):
                # Structural edits never force repartition of unaffected
                # existing pages. Match surviving addresses to former page;
                # new keys form a separate local allocation. If hard budget
                # fails, refuse rather than silently repartition/evict.
                lookup={s.key:s for s in now};claimed=set()
                for index,(p,m) in enumerate(prior[bucket]):
                    slots=tuple(lookup[s.key]for s in p.slots if s.key in lookup)
                    claimed.update(s.key for s in slots)
                    if not slots:continue
                    if slots==p.slots:kept.append((p,m))
                    elif _slotshape(slots)==_slotshape(p.slots):fixed.append((slots,p.width,m))
                    else:
                        facets=_count(slots)
                        # Prefer the same conditioned geometry when structural
                        # edit still fits: avoiding layout search is part of
                        # the policy, not a held-query optimization.
                        if 4*facets<=p.width and (len(slots)==1 or 4*facets<=p.width*CAP) and _geometry(_slotshape(slots),seed,p.width,m) is not None:
                            fixed.append((slots,p.width,m))
                        else:changed[bucket+(str(index),)]=slots
                new=[s for s in now if s.key not in claimed]
                if new:changed[bucket+('new',)]=new
            else:changed[bucket]=now
        remaining=raw_budget-sum(_rawcost(p.slots,p.width,m)for p,m in kept)-sum(_rawcost(*x)for x in fixed)
        require(remaining>=0,'raw layout budget exhausted')
        plan=tuple(fixed)+tuple((c.slots,c.width,c.mode)for c in allocate_fast(changed,seed,remaining,'memory',cache))
        for slots,width,mode in plan:
            geo='flat' if policy=='flat' else mode
            p=CompactPage.capture(body,slots,width,seed,geo,RAW if policy=='raw' else 'adaptive')
            require(p is not None,'source codec not admitted');kept.append((p,mode))
        kept.sort(key=lambda v:min(s.key for s in v[0].slots));pages=tuple(p for p,m in kept);modes=tuple(m for p,m in kept)
        idx={s.key:i for i,p in enumerate(pages)for s in p.slots};require(len(idx)==sum(len(p.slots)for p in pages),'duplicate address')
        stats=MappingProxyType(dict(scanned=scanned,source_checks=scanned+sum(len(slots)for slots,_,_ in plan),planned=len(plan),reused=len(pages)-len(plan),affected=len(affected)))
        result=cls(tracker,predicates,seed,raw_budget,budget,policy,locality,tip,pages,modes,'',MappingProxyType(idx),cache,stats)
        g=_digest(result._manifest());object.__setattr__(result,'generation',g);object.__setattr__(result,'_trusted',g)
        require(result.current() and result.intact(full=True) and result.allocation()['total']<=budget,'compact generation budget or epoch')
        return result
    def refresh(self):
        if self.current() and self.intact(full=True):return self
        return self._build(self.tracker,self.predicates,self.seed,self.raw_budget,self.budget,self.policy,self.locality,self)

    def read_batch(self,keys,cache=None,grouped=True):
        """One decode per touched page in the batch; no persistent field cache."""
        require(type(keys) is tuple and 0<len(keys)<=256,'bounded query batch')
        if not self.current():return tuple(('stale',None)for _ in keys)
        if not self.intact():return tuple(('interference',None)for _ in keys)
        result=[('missing',None)for _ in keys];groups=defaultdict(list)
        for i,k in enumerate(keys):
            if _valid_key(k):
                page=self._index.get(k)
                if type(page) is int and 0<=page<len(self.pages):groups[(page,0 if grouped else i)].append((i,k))
        for (page_id,_),uses in groups.items():
            p=self.pages[page_id]
            if p._validated!=p.seal or p.seal!=sha256(_wire(p.owner,p.slots,p.width,p.seed,p.geo,p.mode,p.payload)).hexdigest():
                for i,k in uses:result[i]=('interference',None)
                continue
            out=factor_decode(p,cache)
            if out is None:
                for i,k in uses:result[i]=('interference',None)
                continue
            slots={s.key:s for s in p.slots};verified={}
            for i,k in uses:
                if k not in slots or k not in out:result[i]=('interference',None);continue
                if k not in verified:
                    f=factual(self.owner,_probe(k));s=slots[k]
                    ok=bool(f.paired.rows and Slot.from_facts(k,f)==s and np.max(np.abs(values(out[k])-values(f.paired)))<=TOL)
                    verified[k]=('recovered',out[k]) if ok else ('source_mismatch',None)
                result[i]=verified[k]
        if not self.current():return tuple(('stale',None)for _ in keys)
        return tuple(result)
