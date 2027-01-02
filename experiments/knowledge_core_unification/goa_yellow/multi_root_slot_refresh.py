"""Caller-held bounded same-process prior multi-root demand certificate.

No global transition claim or persistent HKB copy. Independently issued from
complete current verification, incl every prior demanded slot and root mask.
Each refresh reads all prior demanded slots from actual externally supplied
current Map, with exact current declaration/fit admission. Changed slot
masks mark possibly changed roots. Unaffected projected proof receives new
current receipts only after separate independent complete current verification;
affected roots are cold rederived. Both groups must qualify atomically.
"""
from dataclasses import dataclass,replace
from .proofs import MAX_WORK,Receipt
from .law_catalog import CatalogPin,CatalogBudget
from .recursive_reasoning import RecursiveBudget,_Stop,_Refuse
from .regular_why_not import _Meter
from .multi_root_regular import (_Multi,_queries,_bits,multi_root_regular_read,
    verify_multi_root_regular,certified_multi_root_regular_read,MultiRootRegularResult)
from .regular_recursive import _Ineligible,ObservedHop
from .slot_signatures import SlotSignature
from .extraction import _edge

_TOKEN=object()

@dataclass(frozen=True)
class _Record:
    binding:object
    result:MultiRootRegularResult
    demands:tuple[tuple[str,str,int],...]
    signatures:tuple[SlotSignature,...]

class MultiRootSlotReceipt:
    """Opaque caller-held nonserializable exact bounded same-process receipt."""
    __slots__=('__record',)
    def __init__(self,token=None,record=None):
        if token is not _TOKEN or type(record) is not _Record:raise TypeError('issue by actual complete current verifier only')
        object.__setattr__(self,'_MultiRootSlotReceipt__record',record)
    def __setattr__(self,k,v):raise AttributeError('immutable bounded receipt')
    def __reduce__(self):raise TypeError('same-process receipt cannot be serialized')
    def _record_for(self,token):
        if token is not _TOKEN:raise TypeError('opaque receipt')
        return self.__record

@dataclass(frozen=True)
class MultiRootSlotIssue:
    status:str
    reason:str
    result:MultiRootRegularResult|None
    receipt:MultiRootSlotReceipt|None
    work:int
    read_work:int
    verification_work:int
    capture_work:int
    issuance_work:int
    complete:bool
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True)
class MultiRootSlotRefresh:
    status:str
    reason:str
    unaffected:MultiRootRegularResult|None
    affected:MultiRootRegularResult|None
    unchanged_logical:tuple[int,...]
    possibly_changed:tuple[int,...]
    changed_slots:int
    checked_slots:int
    work:int
    gate_work:int
    rebind_work:int
    current_verification_work:int
    affected_work:int
    complete:bool
    exact_global_change_claimed:bool=False
    predicted_gain:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False
    hkb_support_qualified:bool=False


def _project(result,pin,indices,m):
    # Exact current candidate Isolate nested immutable dataclass values, copy
    # current receipt versions and remap mask positions only when necessary.
    all_roots=len(indices)==len(result.queries);m.charge(len(indices));select=sum(1<<k for k in indices);old_to_new={k:i for i,k in enumerate(indices)}
    def mask(old):
        m.charge()
        if all_roots:return old
        out=0
        for k in _bits(old&select):m.charge();out|=1<<old_to_new[k]
        return out
    def rs(values):m.charge(len(values));return tuple(Receipt(r.id,r.source,pin.generation,pin.scope_version) for r in values)
    def hop(h):m.charge();return ObservedHop(h.subject,h.predicate,h.object,rs(h.receipts))
    def hops(hs):m.charge(len(hs));return tuple(hop(h) for h in hs)
    def guard(g):return None if g is None else hop(g)
    links=[];accepts=[];ai={};states=set();inc=0
    for g in result.link_groups:
        b=mask(g.roots)
        if not b:continue
        l=g.link;m.charge(2+int(l.parent is not None));links.append(replace(g,roots=b,link=replace(l,state=replace(l.state),parent=replace(l.parent) if l.parent is not None else None,hops=hops(l.hops),guard=guard(l.guard))));states.add(l.state);inc+=b.bit_count()
    for i,g in enumerate(result.acceptance_groups):
        b=mask(g.roots)
        if not b:continue
        v=g.value;m.charge(2);ai[i]=len(accepts);accepts.append(replace(g,roots=b,value=replace(v,terminal=replace(v.terminal),hops=hops(v.hops),guard=guard(v.guard),observed_receipts=rs(v.observed_receipts))))
    roots=[]
    for i in indices:
        r=result.roots[i];m.charge(2+len(r.values)+len(r.missing_guards));roots.append(replace(r,query=replace(r.query),values=tuple(replace(v,acceptance=ai[v.acceptance]) for v in r.values)))
    m.charge(1+len(result.productions));return replace(result,pin=replace(pin),queries=tuple(r.query for r in roots),productions=tuple(replace(p) for p in result.productions),roots=tuple(roots),link_groups=tuple(links),acceptance_groups=tuple(accepts),product_states=len(states),root_state_incidence=inc,reason='structural_current_candidate_requires_independent_reverification')


def issue_multi_root_slots(binding,world,pin,queries,laws,*,total_work_units,budget=RecursiveBudget(),catalog_budget=CatalogBudget()):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded receipt issue required')
    r=multi_root_regular_read(binding,world,pin,queries,laws,method='packed',budget=replace(budget,max_work_units=min(total_work_units,budget.max_work_units)),catalog_budget=catalog_budget)
    if not r.complete:return MultiRootSlotIssue(r.status,r.reason,None,None,r.work,r.work,0,0,0,False)
    v=verify_multi_root_regular(binding,world,laws,r,pin=pin,queries=queries,budget=replace(budget,max_work_units=min(total_work_units-r.work,budget.max_work_units)),catalog_budget=catalog_budget,capture_demand_masks=True,capture_slot_signatures=True)
    if not v.ok or v.demand_masks is None or v.slot_signatures is None:return MultiRootSlotIssue('hypothesis',v.reason,None,None,r.work+v.work,r.work,v.work,v.capture_work,0,False)
    m=_Meter(total_work_units-r.work-v.work)
    try:
        m.charge(len(v.demand_masks)+len(v.slot_signatures))
        for (a,p,bits),s in zip(v.demand_masks,v.slot_signatures):
            m.charge(1+len(s.rows))
            if (a,p)!=(s.subject,s.predicate):raise _Refuse('nonexact_prior_slot_capture')
        # Private isolated proof copy, distinct from caller's publicly returned
        # old result. No global registry or stored actual Map; signatures only
        # bounded current local slot row IDs, object and source labels.
        t=_project(r,pin,tuple(range(len(queries))),m)
        m.charge();receipt=MultiRootSlotReceipt(_TOKEN,_Record(binding,t,v.demand_masks,v.slot_signatures))
        return MultiRootSlotIssue(r.status,v.reason,r,receipt,r.work+v.work+m.work,r.work,v.work,v.capture_work,m.work,True)
    except (_Stop,_Refuse,ValueError,TypeError,AttributeError) as ex:return MultiRootSlotIssue('hypothesis',str(ex),None,None,r.work+v.work+m.work,r.work,v.work,v.capture_work,m.work,False)


def refresh_multi_root_slots(binding,world,pin,queries,laws,receipt,*,total_work_units,budget=RecursiveBudget(),catalog_budget=CatalogBudget()):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded slot refresh required')
    e=_Multi(binding,world,pin,queries,laws,replace(budget,max_work_units=min(total_work_units,budget.max_work_units)),catalog_budget)
    checked=changed=0;unchanged_indices=affected_indices=();unaffected=affected=None;gate=reb=vw=aw=0
    def out(status,reason,complete=False):return MultiRootSlotRefresh(status,reason,unaffected if complete else None,affected if complete else None,unchanged_indices if complete else (),affected_indices if complete else (),changed,checked,gate+reb+vw+aw,gate,reb,vw,aw,complete)
    try:
        e.charge();_queries(queries)
        if type(receipt) is not MultiRootSlotReceipt:raise _Refuse('invalid_prior_slot_receipt')
        rec=receipt._record_for(_TOKEN);old=rec.result;oldpin=old.pin
        if rec.binding is not binding or type(pin) is not CatalogPin or pin.owner!=oldpin.owner or pin.context!=oldpin.context or pin.catalog_digest!=oldpin.catalog_digest or pin.law_count!=oldpin.law_count or pin.source_sha256!=oldpin.source_sha256 or queries!=old.queries:raise _Refuse('same_owner_scope_catalog_roots_required')
        e.preflight_multi()
        if e.productions!=old.productions:raise _Refuse('changed_relevant_current_productions')
        if len(rec.signatures)!=len(rec.demands) or len(rec.signatures)>budget.max_demands:raise _Stop('prior_slot_limit')
        bits=0;e.charge(len(rec.signatures))
        for s,(a,p,mask) in zip(rec.signatures,rec.demands):
            e.charge(2);role=e.engine.role(p)
            if (s.subject,s.predicate)!=(a,p) or world.entities.get(a)!=role.domain:raise _Refuse('current_slot_type')
            rows=world.lookup(pin.context,a,p);e.charge()
            if type(rows) is not tuple:raise _Refuse('invalid_actual_slot')
            if len(rows)>budget.max_rows-e.rows:raise _Stop('row_limit')
            e.charge(len(rows));e.rows+=len(rows);same=len(rows)==len(s.rows);previous=None;first_obj=None
            for i,f in enumerate(rows):
                e.engine.require_fact(f);ed=_edge(world,f,a,p,pin.context,pin.scope_version,role);e.charge()
                if previous is not None and ed.id<=previous:raise _Refuse('noncanonical_actual_row_order')
                previous=ed.id
                # This old demanded slot could now be unreachable after a
                # retraction. Do not globally refuse a fresh conflict here;
                # mark changed; actual current proof decides reachability.
                if i==0:first_obj=ed.object
                elif role.functional and ed.object!=first_obj:same=False
                if i>=len(s.rows) or (ed.id,ed.object,ed.source)!=s.rows[i]:same=False
            checked+=1
            if not same:changed+=1;e.charge(e.words);bits|=mask
        e.charge(len(queries));affected_indices=tuple(_bits(bits));unchanged_indices=tuple(_bits(e.allbits^bits));gate=e.engine.work
    except (_Stop,_Refuse,_Ineligible,ValueError,TypeError,KeyError,AttributeError) as ex:
        gate=e.engine.work;return out('refused',str(ex))
    m=_Meter(total_work_units-gate)
    try:
        if unchanged_indices:
            candidate=_project(old,pin,unchanged_indices,m);reb=m.work
            v=verify_multi_root_regular(binding,world,laws,candidate,pin=pin,queries=candidate.queries,budget=replace(budget,max_work_units=min(m.cap-m.work,budget.max_work_units)),catalog_budget=catalog_budget);vw=v.work;m.cap-=vw
            if not v.ok:return out('refused','current_unchanged_reverification:'+v.reason)
            unaffected=candidate
        if affected_indices:
            m.charge(len(affected_indices));reb=m.work;qs=tuple(queries[i] for i in affected_indices)
            a=certified_multi_root_regular_read(binding,world,pin,qs,laws,method='packed',total_work_units=m.cap-m.work,budget=budget,catalog_budget=catalog_budget);aw=a.work;m.cap-=aw
            if not a.complete:return out('refused','current_affected_requalification:'+a.reason)
            affected=a.result
        return out('complete_current_slot_refresh','all_prior_demands_rechecked_current_groups_independently_qualified',True)
    except (_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:
        reb=m.work;return out('refused',str(ex))
