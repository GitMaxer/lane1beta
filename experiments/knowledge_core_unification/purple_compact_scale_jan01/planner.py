"""Bounded neighborhood frontiers for scale; no content or query outcomes.
Only structural addresses/masks enter planning. Exact issuer remains authority.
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
from ..purple_compact_structure_jan01.planner import PlanPolicy,Geometry,frontier,pareto

@dataclass(frozen=True)
class ScalePolicy:
    plan:PlanPolicy=PlanPolicy()
    chunk_slots:int=24
    global_states:int=256
    max_slots:int=4096
    absorb_candidates:int=8
    reserve_pages:int=2
    absorb_pairs:int=8
    def __post_init__(self):
        require(type(self.plan)is PlanPolicy and type(self.chunk_slots)is int and 6<=self.chunk_slots<=128 and type(self.global_states)is int and 8<=self.global_states<=4096 and type(self.max_slots)is int and self.chunk_slots<=self.max_slots<=65536 and type(self.absorb_candidates)is int and 0<=self.absorb_candidates<=64 and type(self.reserve_pages)is int and 0<=self.reserve_pages<=16 and type(self.absorb_pairs)is int and 0<=self.absorb_pairs<=64,'bounded scale policy')

class ScaleGeometry(Geometry):
    def __init__(self,seed,policy):
        require(type(policy)is ScalePolicy,'scale policy');super().__init__(seed,policy.plan);self.scale=policy;self.scale_stats=Counter()
    def accounting(self):return super().accounting()|{'scale':dict(self.scale_stats)}

def chunks(groups,max_slots):
    # Deterministic local context windows, no cross-domain/role mixing.
    # Existing unaffected pages are NEVER assigned again on a repair.
    for domain,slots in sorted(groups.items()):
        contexts=defaultdict(list)
        for s in slots:contexts[s.key[1]].append(s)
        pending=[]
        for context,ss in sorted(contexts.items()):
            ss=sorted(ss,key=lambda s:s.key)
            if pending and len(pending)+len(ss)>max_slots:yield tuple(pending);pending=[]
            while len(ss)>max_slots:
                yield tuple(ss[:max_slots]);ss=ss[max_slots:]
            pending.extend(ss)
        if pending:yield tuple(pending)

def compress(states,limit):
    """Deterministic bounded Pareto beam, always retains exact minimum cost.
    No interpolated layouts, no admission of excess bytes. May sacrifice
    computational optimum, but if each local frontier has a feasible minimum,
    the global minimum-cost exact combination remains present.
    """
    states=pareto(states)
    if len(states)<=limit:return states
    rows=sorted(states.items());n=len(rows);idx={round(i*(n-1)/(limit-1))for i in range(limit)}
    return dict(rows[i]for i in sorted(idx))

def scale_allocate(groups,cache,budget,*,reserve=0.):
    total=sum(map(len,groups.values()));require(total<=cache.scale.max_slots,'scale source inventory work cap')
    local=[]
    for ss in chunks(groups,cache.scale.chunk_slots):
        t=perf_counter();f=frontier(ss,cache,budget);cache.scale_stats['chunks']+=1;cache.scale_stats['chunk_us']+=int((perf_counter()-t)*1e6)
        require(bool(f),'no admissible local neighborhood')
        cache.scale_stats['peak_local_frontier']=max(cache.scale_stats['peak_local_frontier'],len(f));local.append(compress(f,cache.scale.global_states))
    # Compute exact minimum remaining local bytes. Prune impossible prefix
    # combinations before creating paths; retained states bounded at every chunk.
    suffix=[0]*(len(local)+1)
    for i in range(len(local)-1,-1,-1):suffix[i]=suffix[i+1]+min(local[i])
    require(suffix[0]<=budget,'structural layout budget')
    # Exact local minimum known from this pass: reserve as much as feasible
    # without rerunning the expensive candidate geometry search.
    singleton=max((raw_cost((s,),256,'hybrid')for ss in groups.values()for s in ss),default=0)
    slack=min(int(budget*reserve),cache.scale.reserve_pages*singleton)
    budget=max(suffix[0],budget-slack)
    states={0:(0.,())}
    for i,f in enumerate(local):
        nxt={};cap=budget-suffix[i+1]
        for c1,(v1,p1) in states.items():
            for c2,(v2,p2) in f.items():
                c=c1+c2;v=v1+v2
                if c<=cap and(c not in nxt or v<nxt[c][0]):nxt[c]=(v,p1+p2)
        cache.scale_stats['peak_combine_candidates']=max(cache.scale_stats['peak_combine_candidates'],len(nxt))
        states=compress(nxt,cache.scale.global_states);cache.scale_stats['peak_global_states']=max(cache.scale_stats['peak_global_states'],len(states));cache.scale_stats['pruned_states']+=max(0,len(nxt)-len(states))
        require(bool(states),'bounded global frontier')
    return min(states.items(),key=lambda cv:(cv[1][0],cv[0]))[1][1]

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
        pairs=sorted(combinations(eligible,2),key=lambda ps:(sum(len(p.slots)for p in ps),sum(facets(p.slots)for p in ps),tuple(p.seal for p in ps)))[:cache.scale.absorb_pairs]
        for trial in [(p,)for p in eligible]+list(pairs):
            remove={id(p)for p in trial};kept=[p for p in base_kept if id(p)not in remove];groups=defaultdict(list,{d:list(ss)for d,ss in base_groups.items()});local_allowance=base_allowance
            for p in trial:
                groups[_bucket(p.slots[0])].extend(p.slots);local_allowance+=raw_cost(p.slots,p.width,p.geo)
            cache.scale_stats['absorb_attempts']+=1
            if len(trial)>1:cache.scale_stats['pair_absorb_attempts']+=1
            try:choices=plan()
            except ValueError:continue
            absorbed=tuple(sorted(p.seal for p in trial));cache.scale_stats['absorbed_pages']+=len(trial);cache.scale_stats['absorbed_slots']+=sum(len(p.slots)for p in trial);success=True;break
        if not success:kept=base_kept;groups=defaultdict(list,base_groups);local_allowance=base_allowance
        if not success:
            kept=[];fixed=[];groups=defaultdict(list);fallback=True
            for s in slots.values():groups[_bucket(s)].append(s)
            choices=plan()
    plans=tuple(fixed)+tuple((c.slots,c.width,c.geo)for c in choices);planned_ms=(perf_counter()-t)*1e3;reused=len(kept);checks=0
    for ss,width,geo in plans:
        page=CompactPage.capture(owner,ss,width,policy.seed,geo);checks+=len(ss);require(page is not None,'source codec failure');kept.append(page)
    pages=tuple(sorted(kept,key=lambda p:min(s.key for s in p.slots)));require(owner._atlas.epoch==epoch,'concurrent geometry build')
    return CompactM.assemble(owner,policy,epoch,pages,None,dict(source_checks=checks,planned=len(plans),reused=reused,descriptors=len(slots),planner_ms=planned_ms,global_fallback=fallback,absorbed_page_seals=absorbed,structural_cost=sum(raw_cost(p.slots,p.width,p.geo)for p in pages),geometry_delta={k:v-before.get(k,0)for k,v in cache.stats.items()},chunk_delta={k:v-before_scale.get(k,0)for k,v in cache.scale_stats.items()}))
