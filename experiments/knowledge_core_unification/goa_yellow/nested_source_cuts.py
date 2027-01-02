"""Exact bounded minimal exclusion cuts over current nested proof alternatives.

A footprint contains an actual eligible observed head group, all selected
observed body/guard groups, and union of selected Law.fit source groups (the
existing fused semantics exclude any selected law whose source set intersects
caller exclusions). A cut is a diagnostic exclusion mask, not a deletion,
negative fact, trust score, or request for an external action.

Strict complete unfiltered current HKB proof/catalog first. Independent
producer and witness-free table generate exact inclusion-minimal eligible
footprints. Bounded hypergraph transversal and independent branching verify
all inclusion-minimal cuts within declared size. Every cut and each immediate
subset is independently requalified by original current fused source batches.
"""
from dataclasses import dataclass
from itertools import combinations
from .proofs import Query,MAX_WORK
from .law_catalog import CatalogBudget
from .nested_reasoning import NestedBudget
from .extraction import ExtractionBudget
from .qualified_catalog_read import read_qualified_catalog
from .nested_source_independence import (IndependenceBudget,_Index,_Search,_Arena,
    _head_candidates,_Limit as PLimit,_Invalid as PInvalid)
from .nested_source_completeness import (_ClosedSlots,_GeneralTable,
    _Limit as TLimit,_Invalid as TInvalid)
from .nested_source_batch import SourceExclusionRequest,qualify_nested_source_batch

@dataclass(frozen=True)
class CutBudget:
    max_groups:int=64
    max_footprints:int=4096
    max_cut_size:int=4
    max_cuts:int=2048
    max_states:int=65536
    max_requalifications:int=4096
    def __post_init__(self):
        if any(type(x) is not int or x<0 for x in vars(self).values()):raise ValueError('invalid caps')
        if self.max_groups>256 or self.max_footprints>16384 or self.max_cut_size>8 or self.max_cuts>8192 or self.max_states>262144 or self.max_requalifications>16384:raise ValueError('hard cap')

@dataclass(frozen=True)
class Cut:
    groups:tuple[str,...]
    # For every group removed from the cut, a surviving verified current
    # conditional diagnostic footprint exists under that immediate subset.
    minimality:tuple[tuple[str,tuple[str,...]],...]

@dataclass(frozen=True)
class CutResult:
    status:str
    reason:str
    pin:object
    query:Query
    target:str
    head_group:str|None
    caller_exclusions:tuple[str,...]
    protected_groups:tuple[str,...]
    pairwise:bool
    universe:tuple[str,...]
    footprints:tuple[tuple[str,...],...]
    cuts:tuple[Cut,...]
    max_cut_size:int
    complete:bool
    method:str
    work:int
    base_work:int
    alternative_work:int
    dual_work:int
    requalification_work:int
    requalifications:int
    states:int
    bounded_only:bool=True
    hkb_support_qualified:bool=False
    source_authority:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

class _Limit(Exception):pass
class _Refuse(Exception):pass

class _Meter:
    def __init__(self,cap):self.cap=cap;self.work=0
    def charge(self,n=1):
        if self.work+n>self.cap:raise _Limit('work_limit')
        self.work+=n
    def sort(self,values,key=None):
        self.charge(len(values)*(1+len(values).bit_length()));return tuple(sorted(values,key=key))
    def canonical(self,values,key=None):return self.sort(values,key)

def _words(*masks):return max(1,(max((x.bit_length() for x in masks),default=0)+63)//64)

def _insert(bucket,mask,m,bound):
    """Inclusion antichain, exact under monotone exclusion."""
    remove=[]
    for old in bucket:
        m.charge(2*_words(old,mask))
        if old&mask==old:return
        if old&mask==mask:remove.append(old)
    if len(bucket)-len(remove)>=bound:raise _Limit('antichain_limit')
    m.charge(1+len(remove))
    for old in remove:bucket.remove(old)
    bucket.add(mask)

def _producer_footprints(local,laws,target,head_group,exclusions,pairwise,ib,m,universe,bound):
    idx=_Index(local.view,laws,exclusions,ib,m);heads=_head_candidates(idx,local)
    arena=_Arena(ib,m);search=_Search(idx,arena,idx.excluded,pairwise)
    root=search.resolve(local.query.subject,local.query.predicate).get((target,'conditional'),())
    out=set();allbits={g:1<<i for i,g in enumerate(universe)}
    for (obj,g),eid in heads:
        m.charge()
        if obj!=target or (head_group is not None and g!=head_group) or idx.bits[g]&idx.excluded:continue
        for st in root:
            m.charge(idx.words)
            if (st.leaf|st.fit)&idx.bits[g]:continue
            groups=idx.decode(st.leaf|st.fit|idx.bits[g]);m.charge(len(groups));mask=0
            for name in groups:mask|=allbits.get(name,0)
            _insert(out,mask,m,bound)
    return out

def _independent_footprints(local,laws,target,head_group,exclusions,pairwise,ib,m,universe,bound):
    slots=_ClosedSlots(local.view,laws,ib,m,exclusions)
    tab=_GeneralTable(slots,slots.blocked,pairwise)
    root=tab.resolve(local.query.subject,local.query.predicate).conditional_values.get(target,())
    out=set();bits={g:1<<i for i,g in enumerate(universe)};heads=set()
    for e in slots.rows(local.query.subject,local.query.predicate):
        m.charge()
        if e.object==target and (head_group is None or e.source==head_group) and not slots.bits[e.source]&slots.blocked:heads.add(e.source)
    # Independent mapping from current table bits into caller's eligible cut
    # universe. Protected groups remain part of proof validity but uncuttable.
    for g in heads:
        for l,f in root:
            m.charge(slots.words)
            if (l|f)&slots.bits[g]:continue
            z=l|f|slots.bits[g];mask=0
            for name,bit in slots.bits.items():
                m.charge(slots.words)
                if z&bit:mask|=bits.get(name,0)
            _insert(out,mask,m,bound)
    return out

def _bits(mask,m):
    while mask:
        m.charge(_words(mask));bit=mask&-mask;yield bit;mask^=bit

def _berge(edges,b,m):
    """Incremental minimal transversal recurrence, exact up to max_cut_size."""
    hits={0};states=0
    for edge in m.sort(edges,key=lambda x:(x.bit_count(),x)):
        nxt=set()
        for h in m.sort(hits):
            m.charge(_words(h,edge))
            if h&edge:
                _insert(nxt,h,m,b.max_cuts)
            elif h.bit_count()<b.max_cut_size:
                for bit in _bits(edge,m):
                    states+=1
                    if states>b.max_states:raise _Limit('dual_state_limit')
                    _insert(nxt,h|bit,m,b.max_cuts)
        hits=nxt
        if not hits:break
    return hits,states

def _branch(edges,b,m):
    """Independent exact uncovered-edge search, not Berge recurrence."""
    ordered=m.sort(edges,key=lambda x:(x.bit_count(),x));hits=set();seen=set();agenda=[0];states=0
    while agenda:
        m.charge();h=agenda.pop()
        if h in seen:continue
        states+=1
        if states>b.max_states:raise _Limit('independent_dual_state_limit')
        seen.add(h);dominated=False
        for old in hits:
            m.charge(_words(old,h))
            if old&h==old:dominated=True;break
        if dominated:continue
        missing=None
        for edge in ordered:
            m.charge(_words(edge,h))
            if not edge&h:missing=edge;break
        if missing is None:_insert(hits,h,m,b.max_cuts);continue
        if h.bit_count()>=b.max_cut_size:continue
        for bit in _bits(missing,m):
            m.charge();agenda.append(h|bit)
            if len(agenda)>b.max_states:raise _Limit('independent_dual_pending_limit')
    return hits,states

def minimal_source_cuts(world,query,*,target,binding,catalog,pin,laws,total_work_units,
        catalog_budget=CatalogBudget(),nested_budget=NestedBudget(),
        verification_budget=ExtractionBudget(),independence_budget=IndependenceBudget(),
        cut_budget=CutBudget(),caller_exclusions=(),protected_groups=(),head_group=None,
        pairwise_distinct_leaves=False,method='symbolic'):
    """All inclusion-minimal diagnostic cuts within caller cardinality bound.

    Protected groups remain valid proof dependencies but cannot be chosen.
    Caller exclusions are already in effect and are not counted in new cuts.
    No alternative footprint/answer returned if cap or exact requalification
    is incomplete. An absent/unknown target is not a cut; a presently unsupported
    observed head is separately reported, not an empty destructive cut.
    """
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK or method not in ('symbolic','exhaustive'):raise ValueError('invalid cap/method')
    m=_Meter(total_work_units);bw=aw=dw=rw=nr=state_count=0;uni=();fp=();out=();base=None
    def finish(status,reason,ok=False):
        return CutResult(status,reason,pin,query,target,head_group,caller_exclusions,protected_groups,pairwise_distinct_leaves,uni,fp if ok else (),out if ok else (),cut_budget.max_cut_size,ok,method,m.work,bw,aw,dw,rw,nr,state_count)
    def validnames(xs):return type(xs) is tuple and len(xs)<=independence_budget.max_groups and all(type(g) is str and 0<len(g)<=1024 for g in xs) and len(set(xs))==len(xs)
    try:
        if type(query) is not Query or query.object is not None or type(target) is not str or not target or (head_group is not None and (type(head_group) is not str or not head_group)) or not validnames(caller_exclusions) or not validnames(protected_groups) or type(pairwise_distinct_leaves) is not bool:return finish('refused','invalid_query_or_exclusions')
        m.charge(1+len(caller_exclusions)+len(protected_groups))
        base=read_qualified_catalog(world,query,binding=binding,catalog=catalog,pin=pin,laws=laws,total_work_units=total_work_units-m.work,catalog_budget=catalog_budget,nested_budget=nested_budget,verification_budget=verification_budget,shared_prefix=True)
        bw=base.work_units;m.charge(bw)
        if base.status not in ('fact','conditional_derived') or not base.replay_verified:
            if base.read is not None and base.read.nested is not None and base.read.nested.status=='unknown' and base.read.nested.complete:
                return finish('unknown_target','unqualified_current_unknown')
            return finish('unqualified','unfiltered_base:'+base.reason)
        local=base.read.nested;selected=base.read.selection
        if target not in {v.object for v in local.values}:return finish('unknown_target','target_not_currently_grounded')
        m.charge(1+len(selected.declarations)+sum(len(d.path)+len(d.sources)+len(d.fit_versions)+int(d.guard is not None) for d in selected.declarations))
        admitted=selected.materialize(binding)
        head={e.source for e in local.view.edges if e.subject==query.subject and e.predicate==query.predicate and e.object==target};m.charge(len(local.view.edges))
        if not head:return finish('unobserved_conditional_head','no_current_observed_head_group')
        if head_group is not None and head_group not in head:return finish('unknown_head_group','head_group_not_currently_observed')
        groups={e.source for e in local.view.edges};m.charge(len(local.view.edges))
        for law in admitted:m.charge(len(law.sources));groups.update(law.sources)
        groups-=set(caller_exclusions)|set(protected_groups)
        if len(groups)>cut_budget.max_groups:raise _Limit('cut_group_limit')
        uni=m.sort(groups)
        def decode(mask):
            m.charge(len(uni));return tuple(g for i,g in enumerate(uni) if mask>>i&1)
        # Each distinct requalification independently checks original full
        # current catalog + native Map (strict unfiltered proof), exact
        # exclusion tables, and positive witnesses. One batch <=64 masks.
        checked={}
        def requalify(masks):
            nonlocal nr,rw
            unique=[];queued=set()
            for x in masks:
                m.charge()
                if x not in checked and x not in queued:
                    unique.append(x);queued.add(x)
            if nr+len(unique)>cut_budget.max_requalifications:raise _Limit('requalification_limit')
            for j in range(0,len(unique),64):
                part=unique[j:j+64];requests=tuple(SourceExclusionRequest(str(i),tuple(sorted(set(caller_exclusions)|set(decode(x)))),pairwise_distinct_leaves) for i,x in enumerate(part))
                b=qualify_nested_source_batch(world,query,requests,binding=binding,catalog=catalog,pin=pin,laws=laws,total_work_units=total_work_units-m.work,catalog_budget=catalog_budget,nested_budget=nested_budget,verification_budget=verification_budget,independence_budget=independence_budget,max_requests=64,shared_prefix=True)
                m.charge(b.work_units);rw+=b.work_units;nr+=len(part)
                if not b.final_current_pin_verified or b.complete_requests!=len(part):raise _Limit('independent_current_requalification:'+b.reason)
                for x,o in zip(part,b.outcomes):
                    d=o.diagnostic
                    if d is None:raise _Limit('incomplete_source_request')
                    eligible=[]
                    for c in d.candidates:
                        m.charge()
                        if c.object==target and (head_group is None or c.head_group==head_group) and c.status=='independent_conditional':
                            groups=tuple(sorted(set(c.leaf_groups)|set(c.selected_fit_groups)|{c.head_group}));m.charge(len(groups));eligible.append(groups)
                    checked[x]=tuple(eligible)
        if method=='symbolic':
            start=m.work
            a=_producer_footprints(local,admitted,target,head_group,caller_exclusions,pairwise_distinct_leaves,independence_budget,m,uni,cut_budget.max_footprints)
            b=_independent_footprints(local,admitted,target,head_group,caller_exclusions,pairwise_distinct_leaves,independence_budget,m,uni,cut_budget.max_footprints)
            aw=m.work-start;m.charge(len(a)+len(b))
            if a!=b:raise _Refuse('current_eligible_footprint_mismatch')
            fp=tuple(decode(x) for x in m.sort(a,key=lambda x:(x.bit_count(),x)))
            # All symbolic cut/subset requests use one current batch when
            # possible, including the base mask; no avoidable extra strict read.
            if not a:
                requalify((0,))
                if checked[0]:raise _Refuse('baseline_support_mismatch')
                return finish('no_eligible_conditional','observed_head_has_no_eligible_conditional',True)
            if 0 in a:
                full=(1<<len(uni))-1;requalify((0,full))
                if not checked[0] or not checked[full]:raise _Refuse('protected_footprint_mismatch')
                return finish('no_cut_protected','eligible_proof_uses_only_protected_groups',True)
            start=m.work;cuts,s1=_berge(a,cut_budget,m);other,s2=_branch(b,cut_budget,m);state_count=s1+s2;dw=m.work-start
            if cuts!=other:raise _Refuse('independent_dual_mismatch')
            masks=[0]
            for c in m.sort(cuts,key=lambda x:(x.bit_count(),x)):
                masks.append(c)
                for bit in _bits(c,m):masks.append(c^bit)
            requalify(masks)
            if not checked[0]:raise _Refuse('baseline_support_mismatch')
        else:
            # Strong static exhaustive batch: cardinality order with exact
            # monotone pruning of supersets of already verified smaller cuts.
            full=(1<<len(uni))-1
            requalify((0,full) if protected_groups else (0,))
            if not checked[0]:return finish('no_eligible_conditional','observed_head_has_no_eligible_conditional',True)
            if protected_groups and checked[full]:return finish('no_cut_protected','eligible_proof_uses_only_protected_groups',True)
            cuts=set()
            for size in range(1,min(cut_budget.max_cut_size,len(uni))+1):
                candidates=[]
                for combo in combinations(range(len(uni)),size):
                    state_count+=1;m.charge(1+len(combo))
                    if state_count>cut_budget.max_states:raise _Limit('exhaustive_state_limit')
                    mask=sum(1<<i for i in combo);skip=False
                    for old in cuts:
                        m.charge(_words(old,mask))
                        if old&mask==old:skip=True;break
                    if not skip:
                        candidates.append(mask)
                        if len(candidates)>cut_budget.max_requalifications:raise _Limit('exhaustive_candidate_limit')
                requalify(candidates)
                for x in candidates:
                    m.charge()
                    if not checked[x]:
                        if len(cuts)>=cut_budget.max_cuts:raise _Limit('cut_limit')
                        cuts.add(x)
        materialized=[]
        for c in m.sort(cuts,key=lambda x:(x.bit_count(),x)):
            m.charge()
            if checked.get(c) is None or checked[c]:raise _Refuse('cut_does_not_remove_all_current_eligible_proofs')
            minimal=[]
            for bit in _bits(c,m):
                m.charge();survivors=checked.get(c^bit)
                if not survivors:raise _Refuse('cut_not_inclusion_minimal')
                removed=uni[bit.bit_length()-1];minimal.append((removed,survivors[0]))
            materialized.append(Cut(decode(c),tuple(minimal)))
        out=tuple(materialized);m.charge(1+len(out))
        if world.version!=pin.generation or world.scope_versions.get(pin.context)!=pin.scope_version:raise _Refuse('snapshot_changed')
        return finish('minimal_cuts' if out else 'no_cut_within_bound','complete_current_bounded_exclusion_cuts',True)
    except (_Limit,PLimit,TLimit) as e:return finish('incomplete',str(e))
    except (_Refuse,PInvalid,TInvalid,ValueError,TypeError,KeyError,AttributeError) as e:return finish('refused',str(e))

@dataclass(frozen=True)
class CutVerification:
    ok:bool
    reason:str
    work:int

def verify_minimal_cuts(world,query,expected,*,binding,catalog,pin,laws,total_work_units,
                        catalog_budget=CatalogBudget(),nested_budget=NestedBudget(),
                        verification_budget=ExtractionBudget(),independence_budget=IndependenceBudget(),
                        cut_budget=CutBudget()):
    """External current replay; never trust a returned completeness flag."""
    if type(expected) is not CutResult or expected.method not in ('symbolic','exhaustive') or not expected.complete or expected.pin!=pin or expected.query!=query or expected.max_cut_size!=cut_budget.max_cut_size or expected.execution_permitted or expected.write_permitted or expected.source_authority or expected.hkb_support_qualified:
        return CutVerification(False,'invalid_or_stale_cut_receipt',0)
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:return CutVerification(False,'invalid_cap',0)
    if type(expected.universe) is not tuple or type(expected.footprints) is not tuple or type(expected.cuts) is not tuple or len(expected.footprints)>cut_budget.max_footprints or len(expected.cuts)>cut_budget.max_cuts or len(expected.universe)>cut_budget.max_groups:return CutVerification(False,'receipt_shape',0)
    fee=1+len(expected.universe)
    for f in expected.footprints:
        if type(f) is not tuple or len(f)>cut_budget.max_groups:return CutVerification(False,'receipt_footprint_shape',min(fee,total_work_units))
        fee+=1+len(f)
        if fee>total_work_units:return CutVerification(False,'receipt_work_limit',total_work_units)
    for c in expected.cuts:
        if type(c) is not Cut or type(c.groups) is not tuple or type(c.minimality) is not tuple or len(c.groups)>cut_budget.max_cut_size or len(c.minimality)>cut_budget.max_cut_size:return CutVerification(False,'receipt_cut_shape',min(fee,total_work_units))
        fee+=1+len(c.groups)
        for item in c.minimality:
            if type(item) is not tuple or len(item)!=2:return CutVerification(False,'receipt_minimality_shape',min(fee,total_work_units))
            g,foot=item
            if type(foot) is not tuple or len(foot)>independence_budget.max_groups:return CutVerification(False,'receipt_minimality_shape',min(fee,total_work_units))
            fee+=1+len(foot)
        if fee>total_work_units:return CutVerification(False,'receipt_work_limit',total_work_units)
    if fee>total_work_units:return CutVerification(False,'receipt_work_limit',total_work_units)
    r=minimal_source_cuts(world,query,target=expected.target,binding=binding,catalog=catalog,pin=pin,laws=laws,total_work_units=total_work_units-fee,catalog_budget=catalog_budget,nested_budget=nested_budget,verification_budget=verification_budget,independence_budget=independence_budget,cut_budget=cut_budget,caller_exclusions=expected.caller_exclusions,protected_groups=expected.protected_groups,head_group=expected.head_group,pairwise_distinct_leaves=expected.pairwise,method=expected.method)
    ok=r.complete and (r.status,r.universe,r.footprints,r.cuts)==(expected.status,expected.universe,expected.footprints,expected.cuts)
    return CutVerification(ok,'current_complete_cut_replay' if ok else 'current_cut_replay_mismatch:'+r.reason,r.work+fee)
