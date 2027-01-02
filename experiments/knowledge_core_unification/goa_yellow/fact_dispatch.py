"""Explicit caller fact-only FAST dispatch on the exact current HKB slot.

This is *not* automatic routing of a general relation question. A current,
explicitly authorized complete catalog is required so competing law heads
cannot be hidden, but no laws are evaluated in this observation-only mode.
A present functional observation is NOT guaranteed unique logical truth when
competitors exist. Every returned row is a current positive observation;
empty is missing, never negative. Functional clashes are reported atomically.
"""
from dataclasses import dataclass

from .extraction import (EdgeRef,SlotEvidence,_edge,_slot_status,
                         _local_component_types,_require_role,NoncanonicalHKBComponent)
from .law_catalog import CatalogBudget,CatalogPin,LawCatalog,_Meter,_Limit,_Invalid,_pin_current,_text,_catalog_declarations


@dataclass(frozen=True)
class FactOnlyQuery:
    subject: str
    predicate: str
    intent: str  # exact caller-selected literal "observed_fact_only"; no default


@dataclass(frozen=True)
class FactBudget:
    max_work_units: int=512
    max_rows: int=256
    max_nodes: int=256
    max_competing_laws: int=64
    def __post_init__(self):
        if any(type(x) is not int or x<0 for x in vars(self).values()):
            raise ValueError("nonnegative fact-only caps required")
        if self.max_rows>4096 or self.max_nodes>4096 or self.max_competing_laws>4096 or self.max_work_units>10_000_000:
            raise ValueError("fact-only hard cap")


@dataclass(frozen=True)
class FactOnlyRead:
    query: FactOnlyQuery
    pin: CatalogPin
    status: str
    reason: str
    slot: SlotEvidence | None
    observations: tuple[EdgeRef,...]
    competing_law_keys: tuple[str,...]
    work_units: int
    complete_observation_slot: bool
    laws_evaluated: bool=False
    logical_conclusion_qualified: bool=False
    execution_permitted: bool=False
    write_permitted: bool=False


@dataclass(frozen=True)
class FactVerification:
    ok: bool
    reason: str
    work_units: int


def _meter(b):
    # Reuse precharged catalog work meter; this mode has separate exact
    # observation/competitor shape caps.
    return _Meter(CatalogBudget(max_work_units=b.max_work_units))


def _prepare(catalog,world,pin,query,budget,m):
    m.charge(2)
    if type(query) is not FactOnlyQuery or query.intent!="observed_fact_only":
        raise _Invalid("explicit_fact_only_intent_required")
    if type(catalog) is not LawCatalog or world is not catalog._world or pin!=catalog.pin:
        raise _Invalid("current_complete_catalog_required")
    _pin_current(catalog._binding,world,pin,m)
    m.charge(2)
    if not _text(query.subject) or not _text(query.predicate):raise _Invalid("invalid_fact_query")
    role_type,fact_type=_local_component_types(world)
    role=_require_role(world.schema.get(query.predicate),query.predicate,role_type)
    if role is None or world.entities.get(query.subject)!=role.domain or type(role.functional) is not bool:
        raise _Invalid("ill_typed_fact_query")
    # Include every competing law declaration even if stale or guard-inactive.
    # No law can be evaluated or silently dropped using a statistical hint.
    m.charge()
    if catalog._by_head is not None:
        candidates=catalog._by_head.get(query.predicate,())
        if len(candidates)>budget.max_competing_laws:raise _Limit("competing_law_output_limit")
        m.charge(len(candidates));keys=tuple(d.key for d in candidates)
    else:
        keys=[]
        for d in catalog._declarations:
            m.charge()
            if d.head==query.predicate:
                if len(keys)>=budget.max_competing_laws:raise _Limit("competing_law_output_limit")
                m.charge();keys.append(d.key)
        keys=tuple(keys)
    return role,keys,fact_type


def _observe(world,pin,query,role,budget,m,fact_type=None):
    # Legacy observed-sufficient caller uses this same paid local slot probe.
    role_type,actual_fact_type=_local_component_types(world)
    _require_role(role,query.predicate,role_type)
    if fact_type is None:fact_type=actual_fact_type
    m.charge()
    rows=world.lookup(pin.context,query.subject,query.predicate)
    if type(rows) is not tuple:raise _Invalid("nonimmutable_observation_slot")
    if len(rows)>budget.max_rows:raise _Limit("observation_row_limit")
    # Atomic group precharge before touching any row.
    m.charge(len(rows))
    group=[];nodes={query.subject}
    if not budget.max_nodes:raise _Limit("observation_node_limit")
    for row in rows:
        if fact_type is not None and type(row) is not fact_type:raise NoncanonicalHKBComponent("nonexact_HKB_Fact_type")
        e=_edge(world,row,query.subject,query.predicate,pin.context,pin.scope_version,role)
        if group and group[-1].id>=e.id:raise _Invalid("noncanonical_observation_slot")
        group.append(e);nodes.add(e.object)
        if len(nodes)>budget.max_nodes:raise _Limit("observation_node_limit")
    group=tuple(group)
    slot=SlotEvidence(query.subject,query.predicate,role.functional,
                      _slot_status(group,role.functional),tuple(e.id for e in group))
    return slot,group


def read_fact_only(catalog,world,pin,query,budget=FactBudget()):
    m=_meter(budget)
    def fail(status,reason):
        return FactOnlyRead(query,pin,status,reason,None,(),(),m.work,False)
    try:
        role,keys,fact_type=_prepare(catalog,world,pin,query,budget,m)
        slot,group=_observe(world,pin,query,role,budget,m,fact_type)
        return FactOnlyRead(query,pin,slot.status,"current_observations_only",
                             slot,group,keys,m.work,True)
    except _Limit as e:return fail("deferred",str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:
        return fail("refused",str(e))


def _verify_receipt(world,pin,query,result,role,keys,budget,m,fact_type):
    def stop(ok,reason):return FactVerification(ok,reason,m.work)
    m.charge()
    if (type(result) is not FactOnlyRead or result.pin!=pin or result.query!=query
            or not result.complete_observation_slot or result.laws_evaluated
            or result.logical_conclusion_qualified or result.execution_permitted or result.write_permitted
            or type(result.slot) is not SlotEvidence or type(result.observations) is not tuple
            or len(result.observations)>budget.max_rows
            or type(result.competing_law_keys) is not tuple
            or len(result.competing_law_keys)>budget.max_competing_laws):
        return stop(False,"invalid_fact_only_receipt")
    m.charge(len(keys))
    if keys!=result.competing_law_keys:return stop(False,"competing_law_inventory_mismatch")
    slot=result.slot
    if (slot.subject!=query.subject or slot.predicate!=query.predicate
            or slot.functional is not role.functional or type(slot.edge_ids) is not tuple
            or len(slot.edge_ids)!=len(result.observations)):
        return stop(False,"slot_shape_mismatch")
    m.charge()
    rows=world.lookup(pin.context,query.subject,query.predicate)
    if type(rows) is not tuple or len(rows)!=len(result.observations):
        return stop(False,"current_slot_cardinality_mismatch")
    if not budget.max_nodes:return stop(False,"observation_node_limit")
    m.charge(len(rows)*2)
    objects=set();nodes={query.subject};previous=None
    for row,ref,eid in zip(rows,result.observations,slot.edge_ids):
        if fact_type is not None and type(row) is not fact_type:return stop(False,"nonexact_HKB_Fact_type")
        edge=_edge(world,row,query.subject,query.predicate,pin.context,pin.scope_version,role)
        if (type(ref) is not EdgeRef or ref!=edge or eid!=edge.id
                or (previous is not None and edge.id<=previous)):
            return stop(False,"current_observation_receipt_mismatch")
        previous=edge.id;objects.add(edge.object);nodes.add(edge.object)
        if len(nodes)>budget.max_nodes:return stop(False,"observation_node_limit")
    expected="missing" if not rows else "conflict" if role.functional and len(objects)>1 else "observed"
    if result.status!=expected or slot.status!=expected:return stop(False,"observation_status_mismatch")
    return stop(True,"current_observation_slot_and_competitor_inventory")


def verify_fact_only(catalog,world,pin,query,result,budget=FactBudget()):
    """Independent exact direct current slot replay on a trusted local catalog."""
    m=_meter(budget)
    try:
        role,keys,fact_type=_prepare(catalog,world,pin,query,budget,m)
        return _verify_receipt(world,pin,query,result,role,keys,budget,m,fact_type)
    except _Limit as e:return FactVerification(False,str(e),m.work)
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:
        return FactVerification(False,str(e),m.work)


def verify_fact_only_raw(binding,world,laws,pin,query,result,budget=FactBudget()):
    """External receipt verifier without trusting a prior catalog index.

    Fully revalidates the explicit complete raw declarations and exact pin,
    then scans all heads for competitors. Cost is higher and charged separately.
    """
    m=_meter(budget)
    try:
        m.charge(2)
        if type(query) is not FactOnlyQuery or query.intent!="observed_fact_only":
            raise _Invalid("explicit_fact_only_intent_required")
        declarations=_catalog_declarations(binding,world,laws,pin,m)
        m.charge(2)
        if not _text(query.subject) or not _text(query.predicate):raise _Invalid("invalid_fact_query")
        role_type,fact_type=_local_component_types(world)
        role=_require_role(world.schema.get(query.predicate),query.predicate,role_type)
        if role is None or world.entities.get(query.subject)!=role.domain or type(role.functional) is not bool:
            raise _Invalid("ill_typed_fact_query")
        keys=[]
        for d in declarations:
            m.charge()
            if d.head==query.predicate:
                if len(keys)>=budget.max_competing_laws:raise _Limit("competing_law_output_limit")
                m.charge();keys.append(d.key)
        return _verify_receipt(world,pin,query,result,role,tuple(keys),budget,m,fact_type)
    except _Limit as e:return FactVerification(False,str(e),m.work)
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:
        return FactVerification(False,str(e),m.work)
