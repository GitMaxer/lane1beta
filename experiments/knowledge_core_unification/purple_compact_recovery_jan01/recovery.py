"""Certified necessary bounds and explicit staged search, never cap escalation.
No alternate source authority. Candidate admission is ChurnGate.issue only.
"""
from collections import defaultdict,Counter
from dataclasses import dataclass,asdict
from itertools import combinations
from time import perf_counter
from ..hkb.contract import encode,require
from ..hkb.superposition import Slot
from ..hkb.budget_pages import _bucket
from ..hkb.compact_hybrid import CompactPage
from ..purple_hkb_delta_issuance_jan01.issuance import Pending,Incidence
from ..purple_hkb_delta_issuance_jan01.directory import records,seal
from ..purple_hkb_public_interface_jan01.interface import SourceChange
from ..purple_compact_sole_jan01.carrier import CompactM,raw_cost,facets,valid_slot,header
from ..purple_compact_sole_jan01.gate import source_cost,combined_cost,initial_descriptors
from ..purple_compact_structure_jan01.planner import PlanPolicy,frontier
from ..purple_compact_scale_jan01.planner import ScalePolicy,ScaleGeometry,chunks,scale_allocate
from ..purple_compact_churn_jan01.gate import ChurnGate

STAGES=('local','context','global')
@dataclass(frozen=True)
class RecoveryPolicy:
    local_neighbors:int=8
    local_max_absorb:int=6
    local_trials:int=96
    local_slots:int=72
    context_slots:int=256
    global_slots:int=4096
    domain_bridge:bool=False
    bridge_neighbors:int=8
    bridge_max_absorb:int=3
    bridge_trials:int=32
    checks:tuple=(2048,8192,16384)
    seconds:tuple=(4.,20.,90.)
    work_bytes:tuple=(8<<20,8<<20,16<<20)
    def __post_init__(self):
        require(type(self.local_neighbors)is int and 1<=self.local_neighbors<=12 and type(self.local_max_absorb)is int and 1<=self.local_max_absorb<=self.local_neighbors and type(self.local_trials)is int and 1<=self.local_trials<=4096,'bounded local subsets')
        require(all(type(x)is int and x>0 for x in (self.local_slots,self.context_slots,self.global_slots))and self.local_slots<=self.context_slots<=self.global_slots<=65536,'bounded recovery inventory')
        require(type(self.domain_bridge)is bool and type(self.bridge_neighbors)is int and 1<=self.bridge_neighbors<=12 and type(self.bridge_max_absorb)is int and 1<=self.bridge_max_absorb<=self.bridge_neighbors and type(self.bridge_trials)is int and 1<=self.bridge_trials<=256,'explicit bounded same-domain bridge')
        require(type(self.checks)is tuple and len(self.checks)==3 and all(type(x)is int and 1<=x<=1000000 for x in self.checks),'bounded geometry calls')
        require(type(self.seconds)is tuple and len(self.seconds)==3 and all(type(x)in(float,int)and 0<x<=600 for x in self.seconds),'bounded staged search time')
        require(type(self.work_bytes)is tuple and len(self.work_bytes)==3 and all(type(x)is int and 1<=x<=64<<20 for x in self.work_bytes),'bounded numerical work')

class Exhausted(RuntimeError):pass
class RecoveryGeometry(ScaleGeometry):
    def __init__(self,seed,policy,stage):
        i=STAGES.index(stage);chunk=(24,48,96)[i];width=(16,24,24)[i]
        super().__init__(seed,ScalePolicy(plan=PlanPolicy(max_slots=width,work_budget=policy.work_bytes[i],headroom=0.),chunk_slots=chunk,global_states=256,max_slots=policy.global_slots,reserve_pages=0));self.check_limit=policy.checks[i];self.calls=0;self.deadline=perf_counter()+policy.seconds[i]
    def time_check(self):
        if perf_counter()>self.deadline:raise Exhausted('stage time exhausted')
    def check(self,*args):
        self.time_check()
        if self.calls>=self.check_limit:raise Exhausted('stage geometry-call budget exhausted')
        self.calls+=1;return super().check(*args)

def descriptors(delta):
    ss={k:Slot(k,int(v[0],16),v[1])for k,v in records(delta.root).items()};require(all(valid_slot(s)for s in ss.values()),'malformed source directory');return ss

def threshold_units(count,k1,k2):
    """Necessary width units (256 rows/unit) for items of one size threshold.
    Any 256/512 page holds at most k1/k2 such indivisible items. Exact small
    integer relaxation, no CAP/condition assumptions beyond codec envelope.
    """
    return min(2*b2+(max(0,count-b2*k2)+k1-1)//k1 for b2 in range((count+k2-1)//k2+1))

def certified_bounds(g,delta,slots=None,*,audit=False):
    """Necessary, never sufficient; fixed CompactM page envelope only.
    Each page width 256/512 and 4*facets<=width, no cross-domain packing.
    Per-domain threshold relaxation accounts for indivisible slot facets.
    No CAP (stricter planner rule), condition or assumed compression ratio.
    Combined: exact source/directory/incidence + mandatory minimum M/pins.
    """
    require(type(g)is ChurnGate and type(delta)is Pending and delta is g.pending and g.guard.current()and delta.epoch==g.guard.epoch,'unqualified recovery lower bound')
    require(delta.source_seal==seal(delta.root),'altered pending source root');authoritative=descriptors(delta);require(len(authoritative)==delta.count and (slots is None or slots==authoritative),'lower bound descriptor mismatch');slots=authoritative;domains=defaultdict(list);reads=0
    if audit:
        # A claimed infeasibility is independently rechecked against the
        # actual live source inventory, not merely a trusted planner index.
        fresh=Incidence(g.owner);require(fresh.postings==g.incidence.postings and fresh.events==g.incidence.events and fresh.sources==g.incidence.sources,'source incidence audit mismatch')
        expected,reads=initial_descriptors(g.owner,fresh,g.policy);require(expected==records(delta.root)and g.guard.current()and delta.epoch==g.guard.epoch,'source-complete lower bound audit failed')
    for s in slots.values():domains[_bucket(s)].append(s.mask.bit_count())
    basic_units=0;strong_units=0;min_pages=0
    for fs in domains.values():
        n=sum(fs);base=(n+63)//64;units=base;pages=(n+127)//128
        for threshold in sorted(set(fs)):
            count=sum(f>=threshold for f in fs);k1=64//threshold;k2=128//threshold
            units=max(units,threshold_units(count,k1,k2));pages=max(pages,(count+k2-1)//k2)
        basic_units+=base;strong_units+=units;min_pages+=pages
    min_width=256*strong_units;desc=sum(len(encode(s.key))+len(encode(hex(s.mask)))+len(encode(s.proof))for s in slots.values());raw_signal=8*min_width;raw=raw_signal+desc
    source=source_cost(g.owner,g.incidence,delta.root)['total'];base_header=len(encode(header(g.owner,g.policy,())))
    min_page_seals=min_pages*len(encode('0'*64));generation_epoch=72;page_pins=8*min_pages+128;combined=source+base_header+desc+min_page_seals+generation_epoch+page_pins
    return dict(raw_lower=raw,combined_lower=combined,raw_signal_lower=raw_signal,raw_basic_lower=2048*basic_units+desc,raw_basic_width_units=basic_units,raw_threshold_width_units=strong_units,descriptor_components_lower=desc,min_width=min_width,min_pages=min_pages,source_exact=source,empty_header=base_header,page_seals_lower=min_page_seals,generation_epoch=generation_epoch,page_pins_lower=page_pins,facets=sum(sum(fs)for fs in domains.values()),domains=len(domains),slots=len(slots),proof_scope='fixed CompactM envelope; conservative necessary bounds, no CAP or compression assumption',source_root=delta.source_seal,source_epoch=delta.epoch,full_source_inventory_audited=audit,audit_fact_reads=reads)

def minimum_allocate(groups,cache,budget):
    """Minimum exact raw bytes *within enumerated bounded chunk frontiers*.
    No global optimality claim; no false proof when a family misses layouts.
    """
    out=[];cost=0
    for ss in chunks(groups,cache.scale.chunk_slots):
        cache.time_check();f=frontier(ss,cache,budget)
        require(bool(f),'bounded family has no local layout')
        c=min(f);cost+=c;require(cost<=budget,'bounded family minimum exceeds remaining raw cap');out.extend(f[c][1])
    return tuple(out)

def partition_old(prior,slots):
    kept=[];changed=[];claimed=set()
    for p in prior.pages:
        ss=tuple(slots[s.key]for s in p.slots if s.key in slots);claimed.update(s.key for s in ss)
        if ss==p.slots:kept.append(p)
        else:changed.extend(ss)
    changed.extend(s for k,s in sorted(slots.items())if k not in claimed)
    return kept,changed

def trial_sets(stage,kept,changed,policy):
    contexts=defaultdict(set)
    for s in changed:contexts[_bucket(s)].add(s.key[1])
    neighbors=[p for p in kept if _bucket(p.slots[0])in contexts and any(s.key[1]in contexts[_bucket(p.slots[0])]for s in p.slots)]
    neighbors.sort(key=lambda p:(len(p.slots),facets(p.slots),p.width,min(s.key for s in p.slots)))
    if stage=='local':
        pool=neighbors[:policy.local_neighbors];n=0
        for k in range(min(policy.local_max_absorb,len(pool))+1):
            ordered=sorted(combinations(pool,k),key=lambda ps:(sum(len(p.slots)for p in ps),sum(facets(p.slots)for p in ps),tuple(p.seal for p in ps)))
            for choice in ordered:
                if n>=policy.local_trials:raise Exhausted('local subset trial budget exhausted')
                n+=1;yield choice
    elif stage=='context':
        yield tuple(neighbors)
        if policy.domain_bridge:
            # Explicitly authorized physical same-domain bridge, not a
            # semantic context merge. Never mix role/scope/time/predicate.
            ids={id(p)for p in neighbors};pool=[p for p in kept if id(p)not in ids and _bucket(p.slots[0])in contexts]
            pool.sort(key=lambda p:(facets(p.slots),len(p.slots),p.width,min(s.key for s in p.slots)));pool=pool[:policy.bridge_neighbors];n=0
            for k in range(1,min(policy.bridge_max_absorb,len(pool))+1):
                for ps in sorted(combinations(pool,k),key=lambda ps:(sum(facets(p.slots)for p in ps),sum(len(p.slots)for p in ps),tuple(p.seal for p in ps))):
                    if n>=policy.bridge_trials:raise Exhausted('domain bridge trial budget exhausted')
                    n+=1;yield tuple(neighbors)+ps
    else:yield tuple(kept)

def attempt(g,delta,slots,kept,changed,selected,cache,stage,method,policy):
    selected_ids={id(p)for p in selected};retained=[p for p in kept if id(p)not in selected_ids];ss=list(changed)+[s for p in selected for s in p.slots];limit={'local':policy.local_slots,'context':policy.context_slots,'global':policy.global_slots}[stage]
    if len(ss)>limit:return dict(status='slot_work_refused',slots=len(ss)),None
    groups=defaultdict(list)
    for s in ss:groups[_bucket(s)].append(s)
    remain=g.policy.layout_budget-sum(raw_cost(p.slots,p.width,p.geo)for p in retained)
    if remain<0:return dict(status='retained_raw_cap'),None
    try:plan=minimum_allocate(groups,cache,remain)if method=='minimum'else scale_allocate(groups,cache,remain)
    except ValueError as exc:
        if any(x in str(exc)for x in ('option budget','frontier budget','domain work limit','source inventory work cap')):raise Exhausted(str(exc)) from exc
        return dict(status='bounded_family_refused',reason=str(exc),slots=len(ss),remaining_raw=remain),None
    # Candidate groups must cover exactly the source directory subset, with
    # every old unaffected page left intact. An identical prior page may be
    # reused even during a wider plan, preserving existing proof pin.
    planned_keys=[s.key for c in plan for s in c.slots];require(len(planned_keys)==len(set(planned_keys))and set(planned_keys)=={s.key for s in ss},'incomplete recovery plan')
    prior={ (p.slots,p.width,p.geo):p for p in g.issued.pages};pages=list(retained);checks=0
    for c in plan:
        cache.time_check();p=prior.get((c.slots,c.width,c.geo))
        if p is None:p=CompactPage.capture(g.owner,c.slots,c.width,g.policy.seed,c.geo);checks+=len(c.slots)
        if p is None:return dict(status='codec_source_refused',slots=len(ss),source_checks=checks),None
        pages.append(p)
    pages=tuple(sorted(pages,key=lambda p:min(s.key for s in p.slots)));ids={id(p)for p in pages};unchanged={id(p):p.seal for p in kept};reused=sum(id(p)in ids for p in g.issued.pages);absorbed=tuple(sorted(s for pid,s in unchanged.items()if pid not in ids));raw=sum(raw_cost(p.slots,p.width,p.geo)for p in pages)
    require(raw<=g.policy.layout_budget and {s.key for p in pages for s in p.slots}==set(slots),'malformed recovery candidate')
    candidate=CompactM.assemble(g.owner,g.policy,delta.epoch,pages,None,dict(source_checks=checks,planned=len(plan),reused=reused,descriptors=len(slots),structural_cost=raw,recovery_stage=stage,absorbed_page_seals=absorbed))
    need=combined_cost(candidate,g.incidence,delta.root)['combined'];target_contexts={(_bucket(s),s.key[1])for s in changed};bridged=sum(not any((_bucket(s),s.key[1])in target_contexts for s in p.slots)for p in selected);row=dict(status='candidate',method=method,bridged_pages=bridged,raw=raw,combined_need=need,pages=len(pages),source_checks=checks,old_unchanged=len(unchanged),old_reused=sum(pid in ids for pid in unchanged),absorbed=len(absorbed),absorbed_seals=absorbed,selected=len(selected),slots=len(ss))
    if need>g.combined_budget:row['status']='combined_candidate_refused';return row,None
    return row,candidate

def recover(g,delta,*,expected_cap,expected_raw_cap,stages=('local',),policy=RecoveryPolicy()):
    """Caller explicitly lists permitted stages in order; default local only.
    Failure leaves exact same Pending token and caps. No source replay or
    automatic stage beyond caller list. Success only through existing issue.
    """
    require(type(g)is ChurnGate and type(delta)is Pending and delta is g.pending and delta.prior is g.issued and g.guard.current()and delta.epoch==g.guard.epoch,'unqualified explicit recovery')
    require(type(expected_cap)is int and expected_cap==g.combined_budget and type(expected_raw_cap)is int and expected_raw_cap==g.policy.layout_budget,'explicit recovery cap mismatch')
    require(type(policy)is RecoveryPolicy and type(stages)is tuple and bool(stages)and stages==tuple(x for x in STAGES if x in stages)and len(stages)==len(set(stages)),'explicit ordered stages')
    t=perf_counter();old=g.issued;slots=descriptors(delta);bounds=certified_bounds(g,delta,slots);out=[]
    def stop(status,reason):
        require(g.pending is delta and g.issued is old and not old.current()and g.guard.current()and g.combined_budget==expected_cap and g.policy.layout_budget==expected_raw_cap,'pending recovery changed authority')
        frame=SourceChange(delta.epoch,None,delta.source_seal,'source_committed_memory_pending',delta.affected,g._pending_operations,reason)
        return dict(status=status,reason=reason,bounds=bounds,stages=out,frame=asdict(frame),elapsed_ms=(perf_counter()-t)*1e3,raw_cap=expected_raw_cap,combined_cap=expected_cap)
    if bounds['raw_lower']>expected_raw_cap or bounds['combined_lower']>expected_cap:
        bounds=certified_bounds(g,delta,slots,audit=True)
        if bounds['raw_lower']>expected_raw_cap:return stop('proved_raw_infeasible','necessary raw lower bound exceeds immutable cap')
        if bounds['combined_lower']>expected_cap:return stop('proved_combined_infeasible','necessary combined lower bound exceeds immutable cap')
    if len(slots)>policy.global_slots:return stop('search_exhausted','source inventory recovery work limit')
    kept,changed=partition_old(old,slots);exhausted=False
    for stage in stages:
        cache=RecoveryGeometry(g.policy.seed,policy,stage);st=perf_counter();attempts=[];stage_status='bounded_family_exhausted'
        try:
            for selected in trial_sets(stage,kept,changed,policy):
                cache.time_check()
                for method in ('minimum','effort'):
                    row,candidate=attempt(g,delta,slots,kept,changed,selected,cache,stage,method,policy);attempts.append(row)
                    if candidate is None:continue
                    try:new=g.issue(candidate,delta,budget=expected_cap)
                    except (ValueError,TypeError,OverflowError)as exc:row['status']='issuance_refused';row['reason']=str(exc);continue
                    require(new.current()and g.combined_budget==expected_cap and g.policy.layout_budget==expected_raw_cap,'recovery authority changed')
                    row['status']='issued';stage_status='issued';out.append(dict(stage=stage,status=stage_status,attempts=attempts,checks=cache.calls,elapsed_ms=(perf_counter()-st)*1e3,geometry=cache.accounting()))
                    frame=SourceChange(new.epoch,new.generation,new.source_seal,'source_and_memory_current',delta.affected,g._pending_operations);g._pending_operations=()
                    return dict(status='issued',stage=stage,bounds=bounds,stages=out,frame=asdict(frame),elapsed_ms=(perf_counter()-t)*1e3,raw_cap=expected_raw_cap,combined_cap=expected_cap)
        except Exhausted as exc:stage_status='search_exhausted';exhausted=True;attempts.append(dict(status='search_exhausted',reason=str(exc)))
        if stage_status=='bounded_family_exhausted' and (cache.stats.get('work_refused',0)or any(r['status']=='slot_work_refused'for r in attempts)):
            stage_status='search_exhausted';exhausted=True;attempts.append(dict(status='search_exhausted',reason='bounded numeric or slot work excluded candidates'))
        out.append(dict(stage=stage,status=stage_status,attempts=attempts,checks=cache.calls,elapsed_ms=(perf_counter()-st)*1e3,geometry=cache.accounting()))
    return stop('search_exhausted'if exhausted else'bounded_family_exhausted','no admissible candidate in explicitly requested bounded stages; not a global infeasibility proof')
