"""Bounded local work policy; no automatic global repack by default.
The underlying exact geometry/source authority is unchanged.
"""
from collections import defaultdict,Counter
from dataclasses import dataclass
from itertools import combinations
from time import perf_counter
from ..hkb.contract import require
from ..hkb.superposition import Slot
from ..hkb.budget_pages import _bucket
from ..hkb.compact_hybrid import CompactPage
from ..purple_hkb_delta_issuance_jan01.directory import records
from ..purple_compact_sole_jan01.carrier import CompactM,raw_cost,shape,facets,valid_slot
from ..purple_compact_scale_jan01.planner import ScalePolicy,ScaleGeometry,scale_allocate

@dataclass(frozen=True)
class ChurnPolicy:
    scale:ScalePolicy=ScalePolicy()
    absorb_triples:int=0
    max_local_checks:int=512
    max_local_slots:int=48
    allow_global:bool=False
    def __post_init__(self):
        require(type(self.scale)is ScalePolicy and type(self.absorb_triples)is int and 0<=self.absorb_triples<=64 and type(self.max_local_checks)is int and 1<=self.max_local_checks<=100000 and type(self.max_local_slots)is int and 1<=self.max_local_slots<=self.scale.max_slots and type(self.allow_global)is bool,'bounded churn policy')

class LocalLimit(RuntimeError):pass
class ChurnGeometry(ScaleGeometry):
    def __init__(self,seed,churn):
        require(type(churn)is ChurnPolicy,'explicit churn policy');super().__init__(seed,churn.scale);self.churn=churn;self.local_limit=None;self.local_checks=0
    def check(self,*args):
        if self.local_limit is not None:
            if self.local_checks>=self.local_limit:
                self.scale_stats['local_work_refused']+=1;raise LocalLimit('bounded local geometry checks exhausted')
            self.local_checks+=1;self.scale_stats['local_geometry_checks']+=1;self.scale_stats['peak_local_checks']=max(self.scale_stats['peak_local_checks'],self.local_checks)
        return super().check(*args)

def materialize(owner,policy,root,cache,prior=None,*,rebuild=False):
    epoch=owner._atlas.epoch;slots={k:Slot(k,int(v[0],16),v[1])for k,v in records(root).items()};require(all(valid_slot(s)for s in slots.values())and len(slots)<=cache.scale.max_slots,'bounded source directory');t=perf_counter()
    kept=[];fixed=[];groups=defaultdict(list);claimed=set();fallback=False;local_allowance=0;absorbed=()
    before=dict(cache.stats);before_scale=dict(cache.scale_stats)
    if prior is not None:require(type(prior)is CompactM and prior.owner is owner and prior.policy==policy and prior.content_current(),'prior M pin')
    if prior is not None and not rebuild:
        for p in prior.pages:
            ss=tuple(slots[s.key]for s in p.slots if s.key in slots);claimed.update(s.key for s in ss)
            if not ss:continue
            if ss==p.slots:kept.append(p);continue
            if shape(ss)==shape(p.slots):fixed.append((ss,p.width,p.geo));continue
            cond=cache.check(ss,p.width,p.geo)
            if cond is not None and cond[0]<=cache.policy.repair_condition:fixed.append((ss,p.width,p.geo));continue
            groups[_bucket(ss[0])].extend(ss);local_allowance+=raw_cost(p.slots,p.width,p.geo)
    for k,s in sorted(slots.items()):
        if k not in claimed:groups[_bucket(s)].append(s);local_allowance+=raw_cost((s,),256,'hybrid')
    def plan():
        remaining=policy.layout_budget-sum(raw_cost(p.slots,p.width,p.geo)for p in kept)-sum(raw_cost(*x)for x in fixed);require(remaining>=0,'structural layout budget')
        if (kept or fixed)and groups and local_allowance:
            try:return scale_allocate(groups,cache,min(remaining,local_allowance))
            except ValueError:pass
        return scale_allocate(groups,cache,remaining,reserve=cache.policy.headroom if not kept and not fixed else 0.)
    if prior is not None and not rebuild and sum(map(len,groups.values()))+sum(len(ss)for ss,_,_ in fixed)>cache.churn.max_local_slots:raise ValueError('bounded local slot work pending')
    try:choices=plan()
    except ValueError:
        if not kept and not fixed:raise
        # A newly qualified slot may not fit as an extra standalone page.
        # Try bounded same-context neighborhood absorption BEFORE global repack.
        # Physically changed old pages are explicitly audited and reported.
        contexts={d:{s.key[1]for s in ss}for d,ss in groups.items()}
        neighbors=[p for p in kept if _bucket(p.slots[0])in contexts and any(s.key[1]in contexts[_bucket(p.slots[0])]for s in p.slots)]
        neighbors.sort(key=lambda p:(len(p.slots),facets(p.slots),p.width,min(s.key for s in p.slots)))
        success=False;base_kept=list(kept);base_groups={d:list(ss)for d,ss in groups.items()};base_allowance=local_allowance
        eligible=neighbors[:cache.scale.absorb_candidates]
        # Prefer single-page repair; if its metadata growth still exceeds
        # remaining budget, two same-context neighbors may coalesce and free
        # a whole page envelope. Bounded deterministic trials, no global scan.
        rank=lambda ps:(sum(len(p.slots)for p in ps),sum(facets(p.slots)for p in ps),tuple(p.seal for p in ps))
        pairs=sorted(combinations(eligible,2),key=rank)[:cache.scale.absorb_pairs]
        triples=sorted(combinations(eligible,3),key=rank)[:cache.churn.absorb_triples]
        for trial in [(p,)for p in eligible]+list(pairs)+list(triples):
            remove={id(p)for p in trial};kept=[p for p in base_kept if id(p)not in remove];groups=defaultdict(list,{d:list(ss)for d,ss in base_groups.items()});local_allowance=base_allowance
            for p in trial:
                groups[_bucket(p.slots[0])].extend(p.slots);local_allowance+=raw_cost(p.slots,p.width,p.geo)
            cache.scale_stats['absorb_attempts']+=1
            if len(trial)>1:cache.scale_stats['pair_absorb_attempts']+=1
            if len(trial)==3:cache.scale_stats['triple_absorb_attempts']+=1
            if sum(map(len,groups.values()))+sum(len(ss)for ss,_,_ in fixed)>cache.churn.max_local_slots:continue
            try:choices=plan()
            except ValueError:continue
            absorbed=tuple(sorted(p.seal for p in trial));cache.scale_stats['absorbed_pages']+=len(trial);cache.scale_stats['absorbed_slots']+=sum(len(p.slots)for p in trial);success=True;break
        if not success:kept=base_kept;groups=defaultdict(list,base_groups);local_allowance=base_allowance
        if not success:
            if prior is not None and not rebuild and not cache.churn.allow_global:
                cache.scale_stats['local_pending']+=1;raise ValueError('bounded local repair pending; explicit rebuild required')
            kept=[];fixed=[];groups=defaultdict(list);fallback=True
            for s in slots.values():groups[_bucket(s)].append(s)
            choices=plan()
    plans=tuple(fixed)+tuple((c.slots,c.width,c.geo)for c in choices);planned_ms=(perf_counter()-t)*1e3;reused=len(kept);checks=0
    for ss,width,geo in plans:
        page=CompactPage.capture(owner,ss,width,policy.seed,geo);checks+=len(ss);require(page is not None,'source codec failure');kept.append(page)
    pages=tuple(sorted(kept,key=lambda p:min(s.key for s in p.slots)));require(owner._atlas.epoch==epoch,'concurrent geometry build')
    return CompactM.assemble(owner,policy,epoch,pages,None,dict(source_checks=checks,planned=len(plans),reused=reused,descriptors=len(slots),planner_ms=planned_ms,global_fallback=fallback,absorbed_page_seals=absorbed,structural_cost=sum(raw_cost(p.slots,p.width,p.geo)for p in pages),geometry_delta={k:v-before.get(k,0)for k,v in cache.stats.items()},chunk_delta={k:v-before_scale.get(k,0)for k,v in cache.scale_stats.items()}))
