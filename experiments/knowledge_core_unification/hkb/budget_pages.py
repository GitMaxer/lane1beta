"""Detached mixed-width HKB planner. Layout and costs depend only on addresses/masks.

No known field values enter selection. Exact verified source fields enter only
post-admission encoding. Budget is modelled serialized memory, not Python RSS.
"""
from dataclasses import dataclass,field
from hashlib import sha256
from functools import lru_cache
import numpy as np
from .body import KnowledgeBody
from .contract import encode,name,require
from .joint import factual
from .superposition import Slot,_probe,values,LIMIT,TOL
from .hybrid_pages import HybridMemory,HybridPage
from .affine_capacity import _valid_key

CODEC='hkb.budget-pages.v1'
WIDTHS=(256,512)
MODES=('bound','hybrid')
CAP=.90


def _bucket(s):
    # Domain-local update group: separate scopes, times, predicates and
    # directions; adjacent contexts may share a page to avoid singleton waste.
    k=s.key
    return k[0],k[2],k[3],k[4],k[6]


def _entry(slots,width,mode):
    return [width,MODES.index(mode),[(s.key,hex(s.mask),s.proof) for s in slots]]


def _wire(memory,blocks):
    header=[CODEC,memory.owner._owner.namespace,memory.predicates,memory.seed,memory.budget,memory.optimize]
    return encode([header,[_entry(p.slots,len(p.vector),p.mode) for p in blocks]])


def _digest(memory,blocks):
    h=sha256(_wire(memory,blocks))
    for p in blocks:h.update(p.signal)
    return h.hexdigest()


@dataclass(frozen=True)
class Choice:
    slots:tuple
    width:int
    mode:str
    condition:float
    cost:int
    work:int


@lru_cache(maxsize=512)
def _geometry(keys,seed,width,mode):
    # Proof contents deliberately absent from geometry cache key.
    slots=tuple(Slot(k,m,'0'*64) for k,m in keys)
    page=HybridPage(slots,bytes(width*8),mode)
    a=page.design(seed)
    n=sum(s.mask.bit_count() for s in slots)
    if mode=='hybrid':
        a=a[n:,np.arange(4*n)%4!=3]
    s=np.linalg.svd(a,compute_uv=False)
    if s.size!=a.shape[1] or s[-1]<=1e-12*s[0]:return None
    high=max(1.,s[0]) if mode=='hybrid' else s[0]
    low=min(1.,s[-1]) if mode=='hybrid' else s[-1]
    condition=float(high/low)
    return condition if condition<=LIMIT else None


def _choices(slots,seed):
    n=sum(s.mask.bit_count() for s in slots)
    for width in WIDTHS:
        if 4*n>width or (len(slots)>1 and 4*n>width*CAP):continue
        for mode in MODES:
            cond=_geometry(tuple((s.key,s.mask) for s in slots),seed,width,mode)
            if cond is None:continue
            # Dense solve proxy + equal address-read workload + locality penalty.
            # No learned distributions, field values, queries or test labels.
            q=3*n if mode=='hybrid' else 4*n
            rows=width-n if mode=='hybrid' else width
            contexts=len({s.key[1] for s in slots})
            work=(rows*q*q+q*q*q)*(2*len(slots)+contexts)
            cost=8*width+len(encode(_entry(slots,width,mode)))+1
            yield Choice(slots,width,mode,cond,cost,work)


def _pareto(states):
    # For exact integer byte costs retain only points with strictly improving work.
    best=None;out={}
    for cost,(work,path) in sorted(states.items()):
        if best is None or work<best:
            out[cost]=(work,path);best=work
    return out


def _domain_frontier(slots,seed,max_cost):
    slots=tuple(sorted(slots,key=lambda s:s.key));n=len(slots)
    dp=[{} for _ in range(n+1)];dp[0][0]=(0,())
    for i in range(n):
        if not dp[i]:continue
        dp[i]=_pareto(dp[i]);facets=0
        for j in range(i+1,n+1):
            facets+=slots[j-1].mask.bit_count()
            if 4*facets>512:break
            for c in _choices(slots[i:j],seed):
                for cost,(work,path) in dp[i].items():
                    new=cost+c.cost;effort=work+c.work
                    if new<=max_cost and (new not in dp[j] or effort<dp[j][new][0]):
                        dp[j][new]=(effort,path+(c,))
    return _pareto(dp[n])


def _allocate(groups,seed,max_cost,optimize="latency"):
    # Cross-domain global Pareto budget selection without packing across buckets.
    all_states={0:(0,())}
    for k in sorted(groups):
        frontier=_domain_frontier(groups[k],seed,max_cost)
        nxt={}
        for c1,(w1,p1) in all_states.items():
            for c2,(w2,p2) in frontier.items():
                cost=c1+c2;work=w1+w2
                if cost<=max_cost and (cost not in nxt or work<nxt[cost][0]):
                    nxt[cost]=(work,p1+p2)
        all_states=_pareto(nxt)
        if not all_states:break
    require(bool(all_states),'budget: no conditioned allocation')
    return min(all_states.items(),key=lambda kv:(kv[0],kv[1][0]) if optimize=="memory" else (kv[1][0],kv[0]))[1][1]


@dataclass(frozen=True)
class BudgetMemory:
    owner:KnowledgeBody
    predicates:tuple
    seed:int
    budget:int
    epoch:int
    blocks:tuple
    generation:str
    optimize:str="latency"
    _validated_generation:str=field(default='',init=False,repr=False,compare=False)
    _planned_pages:int=field(default=0,init=False,repr=False,compare=False)
    _reused_pages:int=field(default=0,init=False,repr=False,compare=False)
    _source_scan:int=field(default=0,init=False,repr=False,compare=False)

    @classmethod
    def acquire(cls,body,predicates,*,budget,seed=9413,optimize="latency"):
        require(type(body) is KnowledgeBody and type(seed) is int and 0<=seed<2**32,'owner/seed')
        require(type(predicates) is tuple and 0<len(predicates)<=32 and all(name(p) in body.roles for p in predicates) and len(set(predicates))==len(predicates),'predicates')
        require(type(budget) is int and 0<budget<=2**31,'serialized budget')
        require(optimize in ('latency','memory'),'explicit objective')
        return cls(body,tuple(sorted(predicates)),seed,budget,-1,(),'',optimize).refresh()

    def current(self):
        self.owner._atlas._check(self.owner._owner)
        return self.epoch==self.owner._atlas.epoch

    def content_current(self):
        try:
            keys=[]
            for p in self.blocks:
                if type(p) is not HybridPage or type(p.signal) is not bytes or len(p.signal) not in (2048,4096) or not p.slots or type(p.slots) is not tuple or p.mode not in MODES:return False
                if len({_bucket(s) for s in p.slots})!=1:return False
                for s in p.slots:
                    if type(s) is not Slot or not _valid_key(s.key) or type(s.mask) is not int or not 0<s.mask<1<<64 or type(s.proof) is not str or len(s.proof)!=64:return False
                    keys.append(s.key)
            return len(keys)==len(set(keys)) and self.generation==_digest(self,self.blocks) and self.allocation()['total']<=self.budget
        except (TypeError,ValueError,OverflowError,AttributeError):return False

    def refresh(self):
        require((self.epoch==-1 and not self.blocks and self.generation=='') or (self.epoch>=0 and self.content_current()),'corrupt prior budget generation')
        trusted=self._validated_generation==self.generation
        if trusted and self.current():return self
        body=self.owner;epoch=body._atlas.epoch
        items={};groups={};source_scan=0
        for prefix in sorted(body._postings):
            pred,role=prefix[3:5]
            if pred not in self.predicates:continue
            left,right=body.roles[pred];key=prefix+(right if role==left else left,)
            source_scan+=1;f=factual(body,_probe(key))
            if f.paired.rows:
                slot=Slot.from_facts(key,f);items[key]=f.paired;groups.setdefault(_bucket(slot),[]).append(slot)
        old={}
        if trusted:
            for p in self.blocks:old.setdefault(_bucket(p.slots[0]),[]).append(p)
        kept=[];changed={};fixed=[]
        for k,slots in groups.items():
            prior=old.get(k,[])
            old_slots=sorted((s for p in prior for s in p.slots),key=lambda s:s.key)
            now=sorted(slots,key=lambda s:s.key)
            if old_slots==now:kept.extend(prior)
            elif [(s.key,s.mask) for s in old_slots]==[(s.key,s.mask) for s in now]:
                # Revision-only: no geometric change. Preserve prior layout and
                # recompute only the page with changed source pins.
                lookup={s.key:s for s in now}
                for page in prior:
                    current=tuple(lookup[s.key] for s in page.slots)
                    if current==page.slots:kept.append(page);continue
                    width=len(page.vector);mode=page.mode
                    cost=8*width+len(encode(_entry(current,width,mode)))+1
                    fixed.append(Choice(current,width,mode,0.,cost,0))
            else:changed[k]=slots
        # Hard budget charges the exact detailed metadata, generation and epoch.
        # A conservative extra byte accounts for page-array delimiters.
        remaining=self.budget-len(_wire(self,()))-72
        remaining-=sum(8*len(p.vector)+len(encode(_entry(p.slots,len(p.vector),p.mode)))+1 for p in kept)
        require(remaining>=0,'budget: fixed untouched pages exceed budget')
        remaining-=sum(c.cost for c in fixed)
        require(remaining>=0,'budget: source revision exceeds fixed layout')
        plan=tuple(fixed)+_allocate(changed,self.seed,remaining,self.optimize)
        pages=list(kept); prior_exact={ (p.slots,len(p.vector),p.mode): p for p in self.blocks} if trusted else {}
        reused=len(kept)
        for c in plan:
            same=prior_exact.get((c.slots,c.width,c.mode))
            if same is not None:pages.append(same);reused+=1;continue
            blank=HybridPage(c.slots,bytes(8*c.width),c.mode)
            x=np.concatenate([values(items[s.key]) for s in c.slots]);v=blank.design(self.seed)@x
            actual=HybridPage(c.slots,v.astype('<f8').tobytes(),c.mode)
            decoded=actual.unbind(self.seed)
            require(decoded is not None and all(np.max(abs(values(decoded[s.key])-values(items[s.key])))<TOL for s in c.slots),'candidate exact source recovery failed')
            pages.append(actual)
        pages=tuple(sorted(pages,key=lambda p:min(s.key for s in p.slots)))
        result=BudgetMemory(body,self.predicates,self.seed,self.budget,epoch,pages,_digest(self,pages),self.optimize)
        require(body._atlas.epoch==epoch and result.content_current(),'stale or budget exceeded')
        object.__setattr__(result,'_validated_generation',result.generation)
        object.__setattr__(result,'_planned_pages',len(plan));object.__setattr__(result,'_reused_pages',reused);object.__setattr__(result,'_source_scan',source_scan)
        return result

    recover=HybridMemory.recover
    def read_frame(self,packet):
        r=HybridMemory.read_frame(self,packet);r['version']='hkb.budget-read.v1';return r

    def allocation(self):
        payload=sum(len(p.signal) for p in self.blocks);directory=len(_wire(self,self.blocks))
        return dict(codec=CODEC,pages=len(self.blocks),width256=sum(len(p.signal)==2048 for p in self.blocks),width512=sum(len(p.signal)==4096 for p in self.blocks),hybrid=sum(p.mode=='hybrid' for p in self.blocks),bound=sum(p.mode=='bound' for p in self.blocks),slots=sum(len(p.slots) for p in self.blocks),payload=payload,directory=directory,generation_and_epoch=72,total=payload+directory+72,budget=self.budget,optimize=self.optimize,reused=self._reused_pages,planned=self._planned_pages,source_scan=self._source_scan)
