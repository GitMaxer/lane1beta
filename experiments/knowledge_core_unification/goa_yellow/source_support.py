"""Bounded source-independence witness over current HKB law paths.

For HKB Ultimate's declared independence test, a head witness source s is
independent of a proof iff every selected body/guard source avoids the law's
training groups and s. This existential condition permits exact filtered
product reachability. Candidate bitset transport evaluates many s jointly;
scalar per-source reachability is the strong control. These are conditional
law-support diagnostics, not new verified HKB facts or authenticated laws.
"""
from __future__ import annotations

from dataclasses import dataclass
from .proofs import (HKBRecurrentResult, MAX_RULES, MAX_WORK,
                     Query, Receipt, Hop, reason_recurrently_hkb)


MAX_MASKED_BACKPTR = 16_384
MAX_LAYER_STATES = 16_384


@dataclass(frozen=True)
class IndependentWitness:
    object: str
    law: str
    head: Receipt
    guard: Hop | None
    path: tuple[Hop,...]


@dataclass(frozen=True)
class ValueSupport:
    object: str
    status: str  # supported / dependent_match / inferred
    witness: IndependentWitness | None = None


@dataclass(frozen=True)
class SourceSupportResult:
    status: str
    reason: str
    base: HKBRecurrentResult
    values: tuple[ValueSupport,...]
    work: int
    support_work: int
    bitset: bool
    complement: bool
    backpointers: bool
    inverse: bool
    blockers: bool
    blocked_candidates: int
    blocker_work: int
    backpointer_witnesses: int
    inverse_witnesses: int
    scalar_reconstructions: int
    history_fallbacks: int
    complete: bool
    execution_permitted: bool = False


class _Exhausted(Exception): pass


class _Meter:
    def __init__(self,cap):
        self.cap=cap;self.work=0
    def charge(self,n=1):
        if self.work+n>self.cap:raise _Exhausted
        self.work+=n


def _receipt(edge):return Receipt(edge.id,edge.source,edge.version,edge.scope_version)

def _hop(edge):return Hop(edge.subject,edge.predicate,edge.object,(_receipt(edge),))


class _Index:
    def __init__(self,view,meter):
        # Base HKB wrapper already validated current view and every complete
        # slot. Build only an ephemeral bounded index for support diagnostics.
        self.slots={};self.edges={};self.reverse=None
        for e in view.edges:
            meter.charge();self.edges[e.id]=e
        for s in view.slots:
            meter.charge();self.slots[(s.subject,s.predicate)]=s
    def observed(self,subject,predicate,meter):
        meter.charge()
        slot=self.slots.get((subject,predicate))
        if slot is None or slot.status!='observed':return ()
        # The caller charges each row it actually traverses below.
        return slot.edge_ids


    def incoming(self,predicate,obj,meter):
        # Lazily materialize a bounded reverse adjacency over only the
        # query-local observed slots; no HKB/global graph enumeration.
        if self.reverse is None:
            self.reverse={}
            for eid,e in self.edges.items():
                meter.charge()
                if self.slots[(e.subject,e.predicate)].status=='observed':
                    self.reverse.setdefault((e.predicate,e.object),[]).append(eid)
        meter.charge()
        return self.reverse.get((predicate,obj),())


def _filtered_paths(index,subject,law,training,excluded,meter):
    """Independent exact per-source product frontier; reconstruct one path."""
    guard=None
    if law.guard is not None:
        p,value=law.guard
        for eid in index.observed(subject,p,meter):
            meter.charge();edge=index.edges[eid]
            if edge.object==value and edge.source not in training and edge.source!=excluded:
                guard=_hop(edge);break
        if guard is None:return {},None
    frontier={subject:()}
    for p in law.path:
        nxt={}
        for source in sorted(frontier):
            for eid in index.observed(source,p,meter):
                meter.charge();edge=index.edges[eid]
                if edge.source in training or edge.source==excluded:continue
                meter.charge()
                if edge.object not in nxt:nxt[edge.object]=(*frontier[source],_hop(edge))
        frontier=nxt
        if not frontier:break
    return frontier,guard


def _bitset_paths(index,subject,law,sources,meter,keep_history=False,keep_layers=False):
    """For each terminal entity, bit s iff some path excludes source s.

    One bit per eligible head-source group. Across an observed edge from
    source g, clear candidate bit g (and skip training sources entirely); OR
    across alternative paths. Guard choices are treated identically. Charge
    one word unit per up-to-64-bit Boolean operation in addition to row work.
    """
    words=max(1,(len(sources)+63)//64)
    meter.charge(words*(len(sources)+1))
    bits={s:1<<i for i,s in enumerate(sources)}
    full=(1<<len(sources))-1
    training=frozenset(law.sources)
    start=full
    history=[] if keep_history else None
    guard_options=[] if keep_history else None
    history_size=0
    layers=[] if keep_layers else None
    layer_states=0
    if law.guard is not None:
        p,value=law.guard;start=0
        for eid in index.observed(subject,p,meter):
            meter.charge();edge=index.edges[eid]
            if edge.object!=value or edge.source in training:continue
            meter.charge(2*words)
            allowed=full & ~bits.get(edge.source,0)
            start |= allowed
            if guard_options is not None and allowed:
                if history_size>=MAX_MASKED_BACKPTR:
                    history=guard_options=None
                else:
                    meter.charge();guard_options.append((eid,allowed));history_size+=1
        if start==0:return {},bits,words,history,guard_options,layers
    frontier={subject:start}
    if layers is not None:
        meter.charge(len(frontier));layers.append(frontier);layer_states+=len(frontier)
    for p in law.path:
        nxt={}
        layer={} if history is not None else None
        for source in sorted(frontier):
            for eid in index.observed(source,p,meter):
                meter.charge();edge=index.edges[eid]
                if edge.source in training:continue
                meter.charge(words)
                candidate=frontier[source] & ~bits.get(edge.source,0)
                if candidate:
                    meter.charge(words)
                    nxt[edge.object]=nxt.get(edge.object,0)|candidate
                    if history is not None:
                        if history_size>=MAX_MASKED_BACKPTR:
                            history=guard_options=layer=None
                        else:
                            meter.charge();layer.setdefault(edge.object,[]).append((source,eid,candidate));history_size+=1
        if history is not None:history.append(layer)
        frontier=nxt
        if layers is not None:
            if layer_states+len(frontier)>MAX_LAYER_STATES:
                layers=None
            else:
                meter.charge(len(frontier));layers.append(frontier);layer_states+=len(frontier)
        if not frontier:break
    return frontier,bits,words,history,guard_options,layers


def _reconstruct_masked(index,subject,law,obj,bit,words,history,guard_options,meter):
    if len(history)!=len(law.path):raise AssertionError('incomplete masked history')
    backward=[];current=obj
    for p,layer in zip(reversed(law.path),reversed(history)):
        meter.charge()
        for prior,eid,mask in layer.get(current,()):
            meter.charge(words)
            if mask&bit:
                edge=index.edges[eid]
                if edge.subject!=prior or edge.object!=current or edge.predicate!=p:
                    raise AssertionError('invalid masked provenance edge')
                backward.append(_hop(edge));current=prior;break
        else:raise AssertionError('masked witness predecessor missing')
    if current!=subject:raise AssertionError('masked witness root mismatch')
    guard=None
    if law.guard is not None:
        for eid,mask in guard_options:
            meter.charge(words)
            if mask&bit:
                guard=_hop(index.edges[eid]);break
        if guard is None:raise AssertionError('masked witness guard missing')
    return tuple(reversed(backward)),guard


def _reconstruct_inverse(index,subject,law,obj,excluded,training,bit,words,layers,meter):
    """Invert layer-mask recurrence using actual current incoming receipts."""
    if len(layers)!=len(law.path)+1:raise AssertionError('incomplete inverse layer history')
    backward=[];current=obj
    for t in range(len(law.path)-1,-1,-1):
        p=law.path[t]
        for eid in index.incoming(p,current,meter):
            meter.charge();edge=index.edges[eid]
            if edge.source in training or edge.source==excluded:continue
            meter.charge(words)
            if layers[t].get(edge.subject,0)&bit:
                backward.append(_hop(edge));current=edge.subject;break
        else:raise AssertionError('inverse witness predecessor missing')
    if current!=subject:raise AssertionError('inverse witness root mismatch')
    guard=None
    if law.guard is not None:
        p,value=law.guard
        for eid in index.observed(subject,p,meter):
            meter.charge();edge=index.edges[eid]
            if edge.object==value and edge.source not in training and edge.source!=excluded:
                guard=_hop(edge);break
        if guard is None:raise AssertionError('inverse witness guard missing')
    return tuple(reversed(backward)),guard


def _necessary_source_filter(index,subject,law,pending,training,meter):
    """Admissible candidate-source upper bound, never a proof of support.

    All observed rows in the local view with a required role are a superset
    of the query's usable rows. If their nontraining sources are empty, no
    independent proof can traverse that role. If there is exactly one source,
    every such proof must use it. The same argument applies to final incoming
    rows for a particular output and the required functional guard value.
    Remove only head source groups impossible under these necessary conditions.
    """
    roles={p:set() for p in law.path}
    final={obj:set() for obj in pending}
    def add_small(groups,source):
        if len(groups)<2:groups.add(source)
    last=law.path[-1]
    for e in index.edges.values():
        meter.charge()
        if e.predicate not in roles or e.source in training:continue
        if index.slots[(e.subject,e.predicate)].status!='observed':continue
        add_small(roles[e.predicate],e.source)
        if e.predicate==last and e.object in final:add_small(final[e.object],e.source)
    mandatory=set()
    impossible=any(not groups for groups in roles.values())
    for groups in roles.values():
        meter.charge()
        if len(groups)==1:mandatory.update(groups)
    if law.guard is not None:
        p,value=law.guard;groups=set()
        for eid in index.observed(subject,p,meter):
            meter.charge();edge=index.edges[eid]
            if edge.object==value and edge.source not in training:add_small(groups,edge.source)
        if not groups:impossible=True
        if len(groups)==1:mandatory.update(groups)
    filtered={};removed=0
    for obj,groups in pending.items():
        meter.charge(len(groups)+1)
        if impossible or not final[obj]:removed+=len(groups);continue
        terminal=next(iter(final[obj])) if len(final[obj])==1 else None
        keep={s:e for s,e in groups.items() if s not in mandatory and s!=terminal}
        removed+=len(groups)-len(keep)
        if keep:filtered[obj]=keep
    return filtered,removed


def support_hkb(world,view,query:Query,laws:tuple,*,owner:str,
                verification_budget,extension_budget,budget:int,
                bitset:bool=False,complement:bool=True,backpointers:bool=False,
                inverse:bool=False,blockers:bool=False,shared_prefix:bool=False)->SourceSupportResult:
    """Compute conditional support under actual HKB's declared source labels.

    Base proof must be complete, current and conflict-free for all requested
    relation values. `query.object` is intentionally None: a functional or
    nonfunctional competing law's alternative cannot be hidden by choosing
    a desired object. Stale/ambiguous/truncated data never authorizes support.
    No result becomes a HKB fact or native execution permission.

    Work includes current HKB validation/base proof, support metadata and
    scalar or bitset path operations. The initial caller extraction remains
    separately charged. Bitset word operations are logical, not physical.
    """
    if type(budget) is not int or not 0<=budget<=MAX_WORK:raise ValueError('invalid support cap')
    if any(type(x) is not bool for x in (bitset,complement,backpointers,inverse,blockers)):raise ValueError('support operator modes must be bool')
    if (backpointers or inverse) and not bitset:raise ValueError('provenance history requires bitset mode')
    if backpointers and inverse:raise ValueError('choose one provenance history mode')
    if not isinstance(query,Query) or query.object is not None:raise ValueError('query all relation values')
    if type(laws) is not tuple or not laws or len(laws)>MAX_RULES:raise ValueError('bounded HKB Law tuple required')
    base=reason_recurrently_hkb(world,view,query,laws,owner=owner,
                               verification_budget=verification_budget,
                               extension_budget=extension_budget,budget=budget,
                               max_rounds=1,force_rules=True,shared_prefix=shared_prefix)
    meter=_Meter(budget-base.work);known={}
    masked_witnesses=inverse_witnesses=scalar_reconstructions=history_fallbacks=0
    blocked_candidates=blocker_work=0
    def finish(status,why,complete=False):
        return SourceSupportResult(status,why,base,tuple(known[obj] for obj in sorted(known)),
                                   base.work+meter.work,meter.work,bitset,complement,backpointers,inverse,blockers,
                                   blocked_candidates,blocker_work,masked_witnesses,inverse_witnesses,scalar_reconstructions,history_fallbacks,complete)
    if base.reason is None:
        status='budget_exhausted' if 'budget' in base.stop or 'work' in base.stop else 'refused'
        return finish(status,base.stop)
    proof=base.reason.final
    if proof.status!='derived' or not proof.complete:
        return finish(proof.status,proof.reason,proof.complete)
    try:
        index=_Index(base.view,meter)
        head={}
        values={w.object for w in proof.witnesses}
        for eid in index.observed(query.subject,query.predicate,meter):
            meter.charge();e=index.edges[eid]
            if e.object in values:
                head.setdefault(e.object,{}).setdefault(e.source,e)
        # Absence in a closed head slot is open-world inferred, not false.
        for obj in sorted(values):
            meter.charge()
            if obj not in head:known[obj]=ValueSupport(obj,'inferred')
        for law in sorted(laws,key=lambda l:l.key):
            meter.charge()
            training=frozenset(law.sources)
            meter.charge(len(law.sources))
            pending={}
            for obj,groups in head.items():
                if obj in known:continue
                meter.charge(len(groups))
                eligible={s:e for s,e in groups.items() if s not in training}
                if eligible:pending[obj]=eligible
            if blockers and pending:
                before=meter.work
                try:
                    pending,removed=_necessary_source_filter(index,query.subject,law,pending,training,meter)
                finally:
                    blocker_work+=meter.work-before
                blocked_candidates+=removed
            if complement and pending:
                # Any head source outside one training-free witness's used
                # groups is independent immediately. Only its <=depth+guard
                # used groups can require another search for this endpoint.
                paths,guard=_filtered_paths(index,query.subject,law,training,None,meter)
                retry={}
                for obj,groups in sorted(pending.items()):
                    meter.charge()
                    if obj not in paths:continue
                    body=paths[obj]
                    meter.charge(len(body)+int(guard is not None))
                    used={h.receipts[0].source for h in body}
                    if guard is not None:used.add(guard.receipts[0].source)
                    outside=None
                    for source in sorted(groups):
                        meter.charge()
                        if source not in used:outside=source;break
                    if outside is not None:
                        known[obj]=ValueSupport(obj,'supported',IndependentWitness(
                            obj,law.key,_receipt(groups[outside]),guard,body))
                    else:retry[obj]=groups
                pending=retry
            eligible=set()
            for groups in pending.values():
                meter.charge(len(groups));eligible.update(groups)
            sources=tuple(sorted(eligible))
            if not sources:continue
            if bitset:
                reachable,bits,words,history,guard_options,layers=_bitset_paths(
                    index,query.subject,law,sources,meter,keep_history=backpointers,keep_layers=inverse)
                if (backpointers and history is None) or (inverse and layers is None):history_fallbacks+=1
                selected={}
                for obj,groups in sorted(pending.items()):
                    meter.charge()
                    mask=0
                    for s in groups:
                        meter.charge(words);mask|=bits.get(s,0)
                    meter.charge(words);matches=reachable.get(obj,0)&mask
                    if matches:
                        # Least bit gives deterministic head source. Charge
                        # word scan, then reconstruct one actual receipt path
                        # for every selected source (share across outputs).
                        meter.charge(words)
                        i=(matches&-matches).bit_length()-1
                        selected.setdefault(sources[i],[]).append(obj)
                for source,objects in sorted(selected.items()):
                    if history is not None:
                        for obj in objects:
                            body,guard=_reconstruct_masked(index,query.subject,law,obj,bits[source],words,
                                                          history,guard_options,meter)
                            masked_witnesses+=1
                            known[obj]=ValueSupport(obj,'supported',IndependentWitness(
                                obj,law.key,_receipt(head[obj][source]),guard,body))
                    elif layers is not None:
                        for obj in objects:
                            body,guard=_reconstruct_inverse(index,query.subject,law,obj,source,training,
                                                             bits[source],words,layers,meter)
                            inverse_witnesses+=1
                            known[obj]=ValueSupport(obj,'supported',IndependentWitness(
                                obj,law.key,_receipt(head[obj][source]),guard,body))
                    else:
                        scalar_reconstructions+=1
                        paths,guard=_filtered_paths(index,query.subject,law,training,source,meter)
                        for obj in objects:
                            meter.charge()
                            if obj not in paths:raise AssertionError('bitset witness reconstruction failed')
                            known[obj]=ValueSupport(obj,'supported',IndependentWitness(
                                obj,law.key,_receipt(head[obj][source]),guard,paths[obj]))
            else:
                for source in sources:
                    meter.charge()
                    paths,guard=_filtered_paths(index,query.subject,law,training,source,meter)
                    for obj,groups in sorted(pending.items()):
                        meter.charge()
                        if obj not in known and source in groups and obj in paths:
                            known[obj]=ValueSupport(obj,'supported',IndependentWitness(
                                obj,law.key,_receipt(groups[source]),guard,paths[obj]))
                    if all(obj in known for obj in pending):break
            if all(obj in known for obj in values):break
        for obj in sorted(values):
            meter.charge()
            if obj not in known:known[obj]=ValueSupport(obj,'dependent_match')
        statuses={x.status for x in known.values()}
        status='inferred' if 'inferred' in statuses else 'dependent_match' if 'dependent_match' in statuses else 'supported'
        return finish('conditional_'+status,'declared_source_group_support_diagnostic',True)
    except _Exhausted:
        # A partial independent witness is not a complete support assessment.
        return finish('budget_exhausted','source_support_work_limit')
