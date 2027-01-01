"""Geometry-only bounded page frontiers; exact source authority lives in CompactGate.
No content, answers, source values or decoded payloads are used for allocation.
"""
from collections import Counter,OrderedDict,defaultdict
from dataclasses import dataclass
from types import SimpleNamespace
from time import perf_counter
import numpy as np
from ..hkb.contract import require
from ..hkb.superposition import Slot,LIMIT
from ..hkb.budget_pages import _bucket,CAP
from ..hkb.compact_hybrid import CompactPage
from ..purple_compact_walsh_jan01.walsh import Layout,PairCache,exact_gram,layout_key
from ..purple_compact_sole_jan01.carrier import CompactM,raw_cost,shape,facets,valid_slot
from ..purple_hkb_delta_issuance_jan01.directory import records

@dataclass(frozen=True)
class PlanPolicy:
    # fixed costs prior to held outcomes; weight only structural activity
    reserve:float=.15
    mix_penalty:float=.75
    condition_penalty:float=.20
    update_penalty:float=.10
    max_slots:int=12
    headroom:float=.15
    repair_condition:float=4.0
    max_domain_slots:int=256
    max_options:int=4096
    max_states:int=2048
    pair_budget:int=256<<10
    decision_budget:int=128<<10
    work_budget:int=4<<20
    def __post_init__(self):
        require(all(type(x) in (float,int) and 0<=x<=8 for x in (self.reserve,self.mix_penalty,self.condition_penalty,self.update_penalty)),'bounded structural costs')
        require(0<=self.headroom<=.5 and 1<=self.repair_condition<=LIMIT and type(self.max_domain_slots)is int and 1<=self.max_domain_slots<=4096 and type(self.max_options)is int and 1<=self.max_options<=65536 and type(self.max_states)is int and 1<=self.max_states<=65536,'bounded planner search')
        require(type(self.max_slots)is int and 1<=self.max_slots<=32 and all(type(x)is int and 0<=x<=64<<20 for x in (self.pair_budget,self.decision_budget,self.work_budget)),'bounded planner')

@dataclass(frozen=True)
class Candidate:
    slots:tuple
    width:int
    geo:str
    cost:int
    effort:float
    condition:float
    low:float
    high:float

class Geometry:
    def __init__(self,seed,policy):
        self.seed=seed;self.policy=policy;self.pairs=PairCache(policy.pair_budget);self.memo=OrderedDict();self.bytes=0;self.stats=Counter()
    def check(self,slots,width,geo):
        n=facets(slots)
        if 4*n>width or (len(slots)>1 and 4*n>width*CAP):return None
        p=SimpleNamespace(slots=slots,width=width,geo=geo,seed=self.seed);k=layout_key(p,False)
        if k in self.memo:
            self.memo.move_to_end(k);self.stats['hits']+=1;return self.memo[k][0]
        l=Layout.from_page(p,False)
        # conservative known-array bound, not RSS guarantee; full original basis
        work=8*(5*l.q*l.q+10*len(l.keys)*l.width)+4096
        self.stats['peak_work']=max(work,self.stats['peak_work'])
        if work>self.policy.work_budget:self.stats['work_refused']+=1;return None
        self.stats['builds']+=1;t=perf_counter()
        g=exact_gram(l,self.pairs).astype(float)/l.rows
        ev=np.linalg.eigvalsh(g);eps=1e-10*max(1.,float(np.max(np.sum(np.abs(g),axis=1))))
        low=float(ev[0])-eps;high=float(ev[-1])+eps
        if geo=='hybrid':low=min(low,1.);high=max(high,1.)
        self.stats['geometry_us']+=int((perf_counter()-t)*1e6)
        result=None if low<=eps or high>LIMIT*LIMIT*low else (float(np.sqrt(high/low)),low,high)
        if result is None:self.stats['condition_refused']+=1
        cost=112
        if cost<=self.policy.decision_budget:
            while self.bytes+cost>self.policy.decision_budget:self.bytes-=self.memo.popitem(last=False)[1][1];self.stats['evictions']+=1
            self.memo[k]=(result,cost);self.bytes+=cost
        return result
    def accounting(self):return dict(self.stats,decision_bytes=self.bytes,pair=self.pairs.accounting())

def candidate(slots,width,geo,cache):
    g=cache.check(slots,width,geo)
    if g is None:return None
    n=facets(slots);count=len(slots);contexts=len({s.key[1] for s in slots});q=n*(2 if geo=='hybrid' else 3);p=cache.policy
    # expected structural cost: per-context reads, one uniformly local rewrite,
    # layout portability and numerical margin. All coefficients frozen a priori.
    effort=(q*q*width/256+q**3/64+24*count+48)*(1+p.mix_penalty*(contexts-1))
    effort*=1+p.condition_penalty*np.log(max(1.,g[0]))
    effort+=p.update_penalty*(n*n+count*32)+p.reserve*width
    return Candidate(slots,width,geo,raw_cost(slots,width,geo),float(effort),*g)

def pareto(states):
    out={};best=float('inf')
    for cost,(v,path) in sorted(states.items()):
        if v<best:out[cost]=(v,path);best=v
    return out

def orderings(slots):
    # Each ordering preserves complete slot identity; geometry may be chosen by
    # exact condition rather than assuming nearby address strings orthogonal.
    yield tuple(sorted(slots,key=lambda s:s.key))
    yield tuple(sorted(slots,key=lambda s:(s.key[1],-s.mask.bit_count(),s.key)))
    yield tuple(sorted(slots,key=lambda s:(s.mask.bit_count(),s.key)))

def exhaustive_frontier(slots,cache,budget):
    all_states={};seen=set();p=cache.policy
    for order in orderings(slots):
        sig=tuple(s.key for s in order)
        if sig in seen:continue
        seen.add(sig);n=len(order);dp=[{} for _ in range(n+1)];dp[0][0]=(0.,())
        for i in range(n):
            if not dp[i]:continue
            dp[i]=pareto(dp[i]);f=0
            for j in range(i+1,min(n,i+p.max_slots)+1):
                f+=order[j-1].mask.bit_count()
                if 4*f>512:break
                ss=tuple(sorted(order[i:j],key=lambda s:s.key))
                for width in (256,512):
                    for geo in ('hybrid','bound'):
                        c=candidate(ss,width,geo,cache)
                        if c is None:continue
                        for cost,(effort,path) in dp[i].items():
                            nc=cost+c.cost;ne=effort+c.effort
                            if nc<=budget and (nc not in dp[j]or ne<dp[j][nc][0]):dp[j][nc]=(ne,path+(c,))
        for c,v in pareto(dp[n]).items():
            if c not in all_states or v[0]<all_states[c][0]:all_states[c]=v
    return pareto(all_states)

def partitions(slots,max_slots):
    seen=set()
    for order in orderings(slots):
        for target in (4,8,16,24,40,56,96,112):
            for separate in (False,True):
                out=[];ss=[];n=0
                for s in order:
                    f=s.mask.bit_count()
                    if ss and (n+f>target or len(ss)>=max_slots or (separate and s.key[1]!=ss[-1].key[1])):
                        out.append(tuple(sorted(ss,key=lambda s:s.key)));ss=[];n=0
                    ss.append(s);n+=f
                if ss:out.append(tuple(sorted(ss,key=lambda s:s.key)))
                signature=tuple(sorted(tuple(x.key for x in page)for page in out))
                if signature not in seen:seen.add(signature);yield tuple(out)

def frontier(slots,cache,budget):
    # Bounded deterministic partition family instead of evaluating every interval.
    # Candidate count scales with fixed targets × number of slot groups.
    require(len(slots)<=cache.policy.max_domain_slots,'structural domain work limit')
    options={};out={}
    for part in partitions(slots,cache.policy.max_slots):
        # Cheap minimum structural wire rejects impossible partitions, before Gram.
        minimum=sum(raw_cost(ss,256 if 4*facets(ss)<=256*CAP else 512,'hybrid')for ss in part)
        if minimum>budget:continue
        states={0:(0.,())}
        for ss in part:
            k=tuple((s.key,s.mask)for s in ss)
            if k not in options:
                require(len(options)<cache.policy.max_options,'structural option budget')
                cs=[];n=facets(ss)
                for width in (256,512):
                    # No wider page if low structural density and smallest is valid;
                    # width 512 remains eligible for dense/interfering groups.
                    if width==512 and n<=16 and cs:continue
                    for geo in ('hybrid','bound'):
                        if geo=='bound' and cs and cs[-1].width==width and cs[-1].condition<4:continue
                        c=candidate(ss,width,geo,cache)
                        if c is not None:cs.append(c)
                options[k]=tuple(cs)
            nxt={}
            for cost,(v,path) in states.items():
                for c in options[k]:
                    nc=cost+c.cost;nv=v+c.effort
                    if nc<=budget and(nc not in nxt or nv<nxt[nc][0]):nxt[nc]=(nv,path+(c,))
            states=pareto(nxt);require(len(states)<=cache.policy.max_states,'structural frontier budget')
            if not states:break
        for cost,v in states.items():
            if cost not in out or v[0]<out[cost][0]:out[cost]=v
        out=pareto(out);require(len(out)<=cache.policy.max_states,'structural frontier budget')
    return out

def allocate(groups,cache,budget):
    states={0:(0.,())}
    for domain,slots in sorted(groups.items()):
        if not slots:continue
        f=frontier(slots,cache,budget);out={}
        for c1,(v1,p1) in states.items():
            for c2,(v2,p2) in f.items():
                c=c1+c2;v=v1+v2
                if c<=budget and(c not in out or v<out[c][0]):out[c]=(v,p1+p2)
        states=pareto(out);require(len(states)<=cache.policy.max_states,'structural global frontier budget')
        if not states:break
    require(bool(states),'structural layout budget or geometry')
    return min(states.items(),key=lambda cv:(cv[1][0],cv[0]))[1][1]

def materialize(owner,policy,root,cache,prior=None,*,rebuild=False):
    """Keep every untouched page; repair only changed pages and slots.
    If local hard structural budget fails, retry global repack explicitly.
    Source capture only AFTER geometry plan; existing issuance verifies inventory.
    """
    epoch=owner._atlas.epoch;slots={k:Slot(k,int(v[0],16),v[1])for k,v in records(root).items()}
    require(all(valid_slot(s)for s in slots.values()),'descriptor source');t=perf_counter()
    kept=[];fixed=[];groups=defaultdict(list);claimed=set();fallback=False;local_allowance=0
    if prior is not None:
        require(type(prior)is CompactM and prior.owner is owner and prior.policy==policy and prior.content_current(),'prior M pin')
    if prior is not None and not rebuild:
        for p in prior.pages:
            ss=tuple(slots[s.key]for s in p.slots if s.key in slots);claimed.update(s.key for s in ss)
            if not ss:continue
            if ss==p.slots:kept.append(p);continue
            if shape(ss)==shape(p.slots):fixed.append((ss,p.width,p.geo));continue
            # Preserve local geometry if its exact revised condition stays in
            # the fixed engineering margin, avoiding repeated page splitting.
            cond=cache.check(ss,p.width,p.geo)
            if cond is not None and cond[0]<=cache.policy.repair_condition:
                fixed.append((ss,p.width,p.geo));continue
            groups[_bucket(ss[0])].extend(ss);local_allowance+=raw_cost(p.slots,p.width,p.geo)
    for k,s in sorted(slots.items()):
        if k not in claimed:
            groups[_bucket(s)].append(s);local_allowance+=raw_cost((s,),256,'hybrid')
    def plan():
        remaining=policy.layout_budget-sum(raw_cost(p.slots,p.width,p.geo)for p in kept)-sum(raw_cost(*x)for x in fixed)
        require(remaining>=0,'structural layout budget')
        # Reserve headroom up front; a hard tight budget may use all bytes.
        if (kept or fixed) and groups and local_allowance:
            # A local update cannot spend unrelated future capacity merely to
            # make its decoder faster. Only expand if no conditioned repair fits.
            try:return allocate(groups,cache,min(remaining,local_allowance))
            except ValueError:pass
        if not kept and not fixed and cache.policy.headroom:
            try:return allocate(groups,cache,int(remaining*(1-cache.policy.headroom)))
            except ValueError:pass
        return allocate(groups,cache,remaining)
    try:choices=plan()
    except ValueError:
        if not kept and not fixed:raise
        kept=[];fixed=[];groups=defaultdict(list);fallback=True
        for s in slots.values():groups[_bucket(s)].append(s)
        choices=plan()
    plans=tuple(fixed)+tuple((c.slots,c.width,c.geo)for c in choices);planned_ms=(perf_counter()-t)*1e3;reused=len(kept);checks=0
    for ss,width,geo in plans:
        page=CompactPage.capture(owner,ss,width,policy.seed,geo);checks+=len(ss)
        require(page is not None,'source field codec failed');kept.append(page)
    pages=tuple(sorted(kept,key=lambda p:min(s.key for s in p.slots)))
    require(owner._atlas.epoch==epoch,'concurrent geometry build')
    return CompactM.assemble(owner,policy,epoch,pages,None,dict(source_checks=checks,planned=len(plans),reused=reused,descriptors=len(slots),planner_ms=planned_ms,global_fallback=fallback,structural_cost=sum(raw_cost(p.slots,p.width,p.geo)for p in pages)))
