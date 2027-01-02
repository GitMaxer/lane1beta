"""Process-local exact demanded-slot revision qualification.

A handle can only be issued inside a successful actual independent full
certificate call with slot capture. It stores a bounded query-local proof
shape and exact complete observed slot signatures, including empty slots,
not an independently mutable truth store. No external receipt, hash-only
pin, claimed revision delta or serialized handle is accepted.
"""
from dataclasses import dataclass,replace
from weakref import WeakKeyDictionary
from .recursive_reasoning import RecursiveBudget,_Stop,_Refuse
from .law_catalog import CatalogBudget
from .proofs import MAX_WORK,Receipt
from .extraction import _edge
from .regular_recursive import _Regular,_Ineligible,RegularResult,ProductLink,ProductState,RegularValue,ObservedHop,regular_recursive,verify_regular
from .left_regular import _Left,LeftResult,LeftLink,LeftState,LeftValue,left_regular,verify_left_regular
from .recursive_revision import _Meter,_HintInvalid
from .slot_signatures import SlotSignature

_TOKEN=object();_HANDLES=WeakKeyDictionary()

class QuerySlotHandle:
    """Opaque identity, only live in the issuing trusted local process."""
    __slots__=('__weakref__',)
    def __init__(self,token=None):
        if token is not _TOKEN:raise TypeError('use current full certificate issuance')
    def __setattr__(self,k,v):raise AttributeError('opaque immutable handle')
    def __reduce__(self):raise TypeError('query slot handles cannot be serialized')

@dataclass(frozen=True)
class _Record:
    binding:object
    template:object
    current_pin:object
    orientation:str
    signatures:tuple[SlotSignature,...]

@dataclass(frozen=True)
class SlotRead:
    status:str
    reason:str
    result:object|None
    handle:QuerySlotHandle|None
    work:int
    read_work:int
    verification_work:int
    capture_work:int
    gate_work:int
    rebind_work:int
    issuance_work:int
    checked_slots:int
    captured_slots:int
    reused:bool
    complete:bool
    execution_permitted:bool=False
    write_permitted:bool=False

def _isolated_copy(result,pin,m):
    # One metered pass: isolate all nested dataclasses (including state/pin
    # objects), and reconstruct source receipts for current generation.
    def rs(values):
        m.charge(len(values));return tuple(Receipt(r.id,r.source,pin.generation,pin.scope_version) for r in values)
    def hop(h):
        m.charge();return ObservedHop(h.subject,h.predicate,h.object,rs(h.receipts))
    def hops(hs):
        m.charge(len(hs));return tuple(hop(h) for h in hs)
    def guard(g):return None if g is None else hop(g)
    m.charge(2+len(result.productions)+len(result.missing_guards));prods=tuple(replace(p) for p in result.productions);tree=[];values=[]
    if type(result) is LeftResult:
        m.charge(len(result.active_roles))
        for l in result.tree:
            m.charge(2+int(l.parent is not None));tree.append(LeftLink(replace(l.state),replace(l.parent) if l.parent is not None else None,l.rank,l.production,hops(l.hops),guard(l.guard),rs(l.observed_receipts)))
        for v in result.values:m.charge();values.append(replace(v))
    elif type(result) is RegularResult:
        for l in result.tree:
            m.charge(2+int(l.parent is not None));tree.append(ProductLink(replace(l.state),replace(l.parent) if l.parent is not None else None,l.depth,l.production,hops(l.hops),guard(l.guard)))
        for v in result.values:
            m.charge(2);values.append(RegularValue(v.object,v.status,replace(v.terminal),v.rank,v.production,hops(v.hops),guard(v.guard),rs(v.observed_receipts)))
    else:raise _HintInvalid
    return replace(result,pin=replace(pin),query=replace(result.query),productions=prods,tree=tuple(tree),values=tuple(values))

def _register(binding,template,pin,orientation,signatures):
    # Only called after actual full verifier capture or exact current slot
    # equality. Template is private and may outlive its original epoch only
    # as a structurally frozen proof; authority is the separate current pin.
    h=QuerySlotHandle(_TOKEN);_HANDLES[h]=_Record(binding,template,replace(pin),orientation,signatures);return h

def _empty(status,reason,work=0,*,gate=0,checked=0):
    return SlotRead(status,reason,None,None,work,0,0,0,gate,0,0,checked,0,False,False)

def certified_slot_read(binding,world,pin,query,laws,*,orientation,total_work_units,budget=RecursiveBudget(),catalog_budget=CatalogBudget()):
    """Cold exact current read, independent verifier capture and handle issue."""
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK or orientation not in ('left','right'):raise ValueError('invalid slot read policy')
    fn=left_regular if orientation=='left' else regular_recursive;vf=verify_left_regular if orientation=='left' else verify_regular;kw={'global_suffix':True} if orientation=='left' else {}
    r=fn(binding,world,pin,query,laws,budget=replace(budget,max_work_units=min(total_work_units,budget.max_work_units)),catalog_budget=catalog_budget,**kw)
    if not r.complete:return SlotRead(r.status,r.reason,None,None,r.work,r.work,0,0,0,0,0,0,0,False,False)
    v=vf(binding,world,laws,r,pin=pin,query=query,budget=replace(budget,max_work_units=min(total_work_units-r.work,budget.max_work_units)),catalog_budget=catalog_budget,capture_slots=True)
    if not v.ok or v.slot_signatures is None:return SlotRead('hypothesis',v.reason,None,None,r.work+v.work,r.work,v.work,v.capture_work,0,0,0,0,0,False,False)
    m=_Meter(min(total_work_units-r.work-v.work,budget.max_work_units))
    try:
        private=_isolated_copy(r,pin,m);m.charge()
    except (_Stop,_HintInvalid,TypeError,AttributeError) as ex:return SlotRead('hypothesis',str(ex),None,None,r.work+v.work+m.work,r.work,v.work,v.capture_work,0,0,m.work,0,len(v.slot_signatures),False,False)
    h=_register(binding,private,pin,orientation,v.slot_signatures)
    return SlotRead(r.status,v.reason,r,h,r.work+v.work+m.work,r.work,v.work,v.capture_work,0,0,m.work,0,len(v.slot_signatures),False,True)

def refresh_slot_read(binding,world,pin,query,laws,handle,*,orientation,total_work_units,budget=RecursiveBudget(),catalog_budget=CatalogBudget()):
    """Revalidate every previously demanded current slot, or cold rederive.

    If all exact complete slot contents and full catalog/fit authority remain
    equal, the old independently certified closed proof shape is unchanged.
    Reconstruct current generation receipts and issue a new opaque handle.
    Any changed slot forces cold full read+fresh independent certificate;
    current conflict/stale/budget refusal is never bypassed by old evidence.
    """
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK or orientation not in ('left','right'):raise ValueError('invalid slot refresh policy')
    if type(handle) is not QuerySlotHandle or handle not in _HANDLES:return _empty('refused','invalid_slot_handle')
    record=_HANDLES[handle];old=record.template;oldpin=record.current_pin
    if binding is not record.binding or oldpin.owner!=pin.owner:return _empty('refused','foreign_slot_handle')
    if total_work_units==0:return _empty('hypothesis','work_limit')
    check=1;checked=0
    def cold(gate,checked):
        if gate>total_work_units:return _empty('hypothesis','work_limit',total_work_units,gate=total_work_units,checked=checked)
        c=certified_slot_read(binding,world,pin,query,laws,orientation=orientation,total_work_units=total_work_units-gate,budget=budget,catalog_budget=catalog_budget)
        return replace(c,work=c.work+gate,gate_work=gate,checked_slots=checked)
    # Query/scope/catalog change cannot inherit old proof authority. Caller
    # supplies explicit current complete catalog; normal cold path rechecks.
    if record.orientation!=orientation or old.query!=query or oldpin.context!=pin.context or oldpin.catalog_digest!=pin.catalog_digest or oldpin.law_count!=pin.law_count:
        return cold(check,0)
    rb=replace(budget,max_work_units=min(total_work_units,budget.max_work_units));engine_cls=_Left if orientation=='left' else _Regular;kw={'global_suffix':True} if orientation=='left' else {}
    e=engine_cls(binding,world,pin,query,laws,rb,catalog_budget,**kw)
    try:
        e.charge(check);e.preflight()
        if e.productions!=old.productions:raise _Refuse('current_production_mismatch')
        if len(record.signatures)>budget.max_demands:raise _Stop('slot_limit')
        if len(old.tree)+len(old.values)>min(budget.max_values,budget.max_states):raise _Stop('retained_proof_limit')
        e.charge(len(old.tree)+len(old.values))
        if any((l.rank if orientation=='left' else l.depth)>budget.max_rank for l in old.tree) or any(v.rank>budget.max_rank for v in old.values):raise _Stop('rank_limit')
        # Signatures came from the independently verified query-demand closure,
        # never from a caller's delta or one selected witness path. Empty slots
        # are included. Actual current lookups are atomic.
        for prior in record.signatures:
            # Stream exact canonical current HKB rows; no regrouping, receipt
            # allocation or sorting needed. Still inspect every row atomically
            # and check current functional ambiguity before any fallback.
            e.charge(2);role=world.schema[prior.predicate]
            if world.entities.get(prior.subject)!=role.domain:raise _Refuse('slot_type')
            rows=world.lookup(pin.context,prior.subject,prior.predicate)
            if type(rows) is not tuple:raise _Refuse('invalid_lookup')
            if len(rows)>budget.max_rows-e.rows:raise _Stop('row_limit')
            e.charge(1+2*len(rows));e.rows+=len(rows);same=len(rows)==len(prior.rows);previous=None;first_obj=None
            for i,row in enumerate(rows):
                ed=_edge(world,row,prior.subject,prior.predicate,pin.context,pin.scope_version,role)
                if previous is not None and ed.id<=previous:raise _Refuse('noncanonical_current_slot')
                previous=ed.id
                if first_obj is None:first_obj=ed.object
                elif role.functional and ed.object!=first_obj:raise _Refuse('observed_functional_conflict')
                if i>=len(prior.rows) or (ed.id,ed.object,ed.source)!=prior.rows[i]:same=False
            checked+=1
            if not same:return cold(e.engine.work,checked)
        # Every previously demanded current slot equals the fully verified
        # old shape. Reconstruct the public proof once with current receipts;
        # private structural template is never returned nor recopied.
        m=_Meter(min(total_work_units-e.engine.work,budget.max_work_units));public=_isolated_copy(old,pin,m)
        m.charge(2);public=replace(public,reason='complete_current_slot_equality_and_catalog_verified',work=m.work,rows=e.rows,slots=checked,states=0)
        m.charge();h=_register(binding,old,pin,orientation,record.signatures)
        return SlotRead(public.status,public.reason,public,h,e.engine.work+m.work,0,0,0,e.engine.work,m.work-1,1,checked,len(record.signatures),True,True)
    except _Stop as ex:
        extra=m.work if 'm' in locals() else 0;return _empty('hypothesis',str(ex),e.engine.work+extra,gate=e.engine.work,checked=checked)
    except (_Refuse,_Ineligible,_HintInvalid,ValueError,TypeError,KeyError,AttributeError) as ex:
        extra=m.work if 'm' in locals() else 0;return _empty('refused',str(ex),e.engine.work+extra,gate=e.engine.work,checked=checked)
