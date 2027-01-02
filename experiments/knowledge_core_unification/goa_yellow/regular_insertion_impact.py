"""Prospective typed-slot upper bound from complete current regular demand.

The theorem assumes ONE valid externally supplied positive row addition to an
otherwise identical immutable actual HKB Map (schema/entities/declarations
unchanged). It concerns logical endpoints and observed/conditional status,
not work, witness choice, source receipt freshness, empirical support, or
truth of a future observation. A relevant fit-scope change is invalidation,
not gain. No row/object/source is proposed, and no Map is written.
"""
from dataclasses import dataclass,replace,asdict
from hashlib import sha256
import json
from .proofs import Query,MAX_WORK
from .law_catalog import CatalogPin,CatalogBudget
from .hkb_direct import HKBReadBinding,_binding_current
from .recursive_reasoning import RecursiveBudget,_Stop,_Refuse
from .regular_recursive import RegularResult,verify_regular
from .regular_why_not import _Meter,_typed_target

@dataclass(frozen=True,order=True)
class InsertionSlot:
    scope:str
    subject:str
    predicate:str

@dataclass(frozen=True)
class ImpactRequest:
    id:str
    pin:CatalogPin
    query:Query
    target:str|None
    closure:RegularResult

@dataclass(frozen=True)
class DemandQualification:
    id:str
    pin:CatalogPin
    query:Query
    target:str|None
    demand_slots:tuple[tuple[str,str],...]
    current_signature_digest:str
    relevant_fit_scopes:tuple[str,...]

@dataclass(frozen=True)
class SlotImpact:
    slot:InsertionSlot
    possibly_changed:tuple[str,...]
    unchanged_logical:tuple[str,...]
    invalidated_fit:tuple[str,...]
    @property
    def possibly_changed_upper_bound(self):return len(self.possibly_changed)
    @property
    def not_certified_unchanged_upper_bound(self):return len(self.possibly_changed)+len(self.invalidated_fit)

@dataclass(frozen=True)
class InsertionImpact:
    status:str
    reason:str
    demands:tuple[DemandQualification,...]
    impacts:tuple[SlotImpact,...]
    work:int
    verification_work:int
    complete:bool
    current_receipt_authority_after_insertion:bool=False
    predicted_gain:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True)
class ImpactVerification:
    ok:bool
    reason:str
    work:int


def _text(x):return type(x) is str and 0<len(x)<=256 and x.strip()==x and all(ord(c)>=32 for c in x)

def insertion_impact(binding,world,laws,requests,slots,*,total_work_units,budget=RecursiveBudget(),catalog_budget=CatalogBudget()):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded impact work required')
    m=_Meter(total_work_units);vw=0
    def out(status,reason,demands=(),impacts=(),complete=False):
        r=InsertionImpact(status,reason,demands,impacts,m.work+vw,vw,complete)
        assert r.work<=total_work_units
        return r
    try:
        m.charge()
        if type(binding) is not HKBReadBinding or not _binding_current(binding) or type(world) is not binding.map_type:raise _Refuse('actual_current_hkb_required')
        if type(requests) is not tuple or not 1<=len(requests)<=128 or type(slots) is not tuple or not 1<=len(slots)<=128 or type(laws) is not tuple or len(laws)>catalog_budget.max_catalog_laws:raise _Refuse('bounded_explicit_requests_and_slots_required')
        m.charge(len(requests)+len(slots)+len(laws))
        seen=set();semantic_requests=set();owner=None;demands=[];by={}
        for law in laws:
            if type(law) is not binding.law_type:raise _Refuse('actual_law_required')
            if law.key in by:raise _Refuse('duplicate_law')
            by[law.key]=law
        for q in requests:
            if type(q) is not ImpactRequest or not _text(q.id) or q.id in seen or type(q.pin) is not CatalogPin or type(q.query) is not Query or q.query.object is not None or type(q.closure) is not RegularResult:raise _Refuse('invalid_impact_request')
            if owner is None:owner=q.pin.owner
            if owner!=q.pin.owner:raise _Refuse('mixed_owner_requests')
            seen.add(q.id);_typed_target(binding,world,q.query,q.target,m)
            signature=(q.pin.context,q.query,q.target)
            if signature in semantic_requests:raise _Refuse('duplicate_semantic_request')
            semantic_requests.add(signature)
            v=verify_regular(binding,world,laws,q.closure,pin=q.pin,query=q.query,budget=replace(budget,max_work_units=min(total_work_units-m.work-vw,budget.max_work_units)),catalog_budget=catalog_budget,capture_slots=True)
            vw+=v.work
            if not v.ok or v.slot_signatures is None:return out('refused','current_complete_demand_unverified:'+v.reason)
            # Keep only demand keys + digest of independently current actual row
            # signatures, never a second fact store or future receipt authority.
            m.cap=total_work_units-vw
            fit=set();m.charge(len(q.closure.productions))
            for prod in q.closure.productions:
                law=by[prod.key];m.charge(len(law.fit_versions));fit.update(s for s,_ in law.fit_versions)
            m.charge(len(fit)*(1+len(fit).bit_length()))
            keys=[];h=sha256();m.charge(len(v.slot_signatures))
            for s in v.slot_signatures:
                keys.append((s.subject,s.predicate));m.charge(1+len(s.rows))
                h.update(json.dumps(asdict(s),sort_keys=True,ensure_ascii=False,separators=(',',':')).encode());h.update(b'\n')
            demands.append(DemandQualification(q.id,q.pin,q.query,q.target,tuple(keys),h.hexdigest(),tuple(sorted(fit))))
        # Current verified all slots, not just empty slots. Index current keys
        # exactly once; future recursive reach is covered by first divergence.
        lookup={};fits={}
        for d in demands:
            m.charge(len(d.demand_slots)+len(d.relevant_fit_scopes))
            lookup[d.id]=frozenset(d.demand_slots);fits[d.id]=frozenset(d.relevant_fit_scopes)
        results=[];seen=set()
        for s in slots:
            m.charge()
            if type(s) is not InsertionSlot or not all(_text(x) for x in (s.scope,s.subject,s.predicate)) or s in seen:raise _Refuse('invalid_or_duplicate_typed_insertion_slot')
            seen.add(s);role=world.schema.get(s.predicate)
            if role is None or world.entities.get(s.subject)!=role.domain:raise _Refuse('ill_typed_insertion_slot')
            p=[];u=[];f=[]
            for d in demands:
                m.charge()
                if s.scope in fits[d.id]:f.append(d.id)
                elif s.scope==d.pin.context and (s.subject,s.predicate) in lookup[d.id]:p.append(d.id)
                else:u.append(d.id)
            results.append(SlotImpact(s,tuple(p),tuple(u),tuple(f)))
        return out('qualified_prospective_bound','single_valid_positive_addition_same_schema_catalog_fit_only',tuple(demands),tuple(results),True)
    except (_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:return out('refused',str(ex))


def verify_insertion_impact(binding,world,laws,requests,slots,result,*,total_work_units,budget=RecursiveBudget(),catalog_budget=CatalogBudget()):
    # Fresh actual current verification, not trust in a caller-supplied digest.
    if type(result) is not InsertionImpact or result.complete is not True:return ImpactVerification(False,'incomplete_or_foreign_impact',0)
    x=insertion_impact(binding,world,laws,requests,slots,total_work_units=total_work_units,budget=budget,catalog_budget=catalog_budget)
    return ImpactVerification(x.complete and x==result,'exact_current_demand_and_bound_replay' if x.complete and x==result else 'impact_mismatch_or_incomplete',x.work)


def audit_external_single_insertion(binding,old,new,row,*,total_work_units):
    """Optional expensive read-only transition audit for a supplied actual row.

    This is not part of prospective selection. The pinned Map has no trusted
    change log, so exact whole-transition qualification requires scanning old
    content; never represent a local slot comparison as global change proof.
    """
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded transition audit required')
    m=_Meter(total_work_units)
    try:
        m.charge()
        if type(binding) is not HKBReadBinding or not _binding_current(binding) or type(old) is not binding.map_type or type(new) is not binding.map_type or type(row) is not binding.read_fn.__globals__.get('Fact'):raise _Refuse('actual_hkb_transition_required')
        if old is new or old.version==new.version or row.key in old.records or new.records.get(row.key)!=row or len(new.records)!=len(old.records)+1 or len(new.entities)!=len(old.entities) or len(new.roles)!=len(old.roles):raise _Refuse('not_single_insertion_shape')
        m.charge(len(old.roles)+len(old.entities)+len(old.records)+1)
        if old.roles!=new.roles or old.entities!=new.entities or any(new.records.get(k)!=f for k,f in old.records.items()):raise _Refuse('other_content_changed')
        return ImpactVerification(True,'exact_external_single_positive_row_transition',m.work)
    except (_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:return ImpactVerification(False,str(ex),m.work)
