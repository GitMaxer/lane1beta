"""Exact revision refresh for an explicitly authorized declaration-only catalog.

Refresh retains immutable structural declaration indexes, never facts, proof
nodes, query answers, geometry, guard truth or scope identities. Every current
caller re-authorizes the complete raw Law tuple and new Map/scope pin. Exact
declaration equality is checked independently by key; a changed declaration or
fit pin requires ordinary issuance. Current roles and guard entity types are
rechecked, and changed signatures trigger exact type validation of all
affected declarations. Fit scope pins are checked only as diagnostics here,
never rewritten; ordinary selection rechecks every reachable pin and nested
reasoning reads every grounded guard/current observation from the new Map.
"""
from dataclasses import dataclass
from types import MappingProxyType

from .law_catalog import (CatalogBudget,CatalogIssue,LawCatalog,_ISSUE_TOKEN,
    _Meter,_Invalid,_Limit,_pin_current,_declare,_validate_type,_index)


_REFRESH_TOKEN=object()


@dataclass(frozen=True)
class RefreshIssue:
    status: str
    reason: str
    plan: object | None
    work_units: int


@dataclass(frozen=True)
class CatalogRefresh:
    status: str
    reason: str
    catalog: LawCatalog | None
    plan: object | None
    work_units: int
    declarations_checked: int = 0
    role_signatures_checked: int = 0
    guard_types_checked: int = 0
    affected_declarations_rechecked: int = 0
    stale_fit_pairs: tuple[tuple[str,str], ...] = ()
    execution_permitted: bool = False
    write_permitted: bool = False


class RefreshPlan:
    """Process-local immutable indexes and type signatures, not an auth token."""
    __slots__=("_catalog","_keys","_role_dependents","_guard_dependents",
               "_role_signatures","_guard_types","_fit_pairs")

    def __init__(self,catalog,keys,roles,guards,role_signatures,guard_types,fit_pairs,*,_token=None):
        if _token is not _REFRESH_TOKEN:raise ValueError("use validated refresh plan issuance")
        object.__setattr__(self,"_catalog",catalog)
        object.__setattr__(self,"_keys",keys)
        object.__setattr__(self,"_role_dependents",roles)
        object.__setattr__(self,"_guard_dependents",guards)
        object.__setattr__(self,"_role_signatures",role_signatures)
        object.__setattr__(self,"_guard_types",guard_types)
        object.__setattr__(self,"_fit_pairs",fit_pairs)

    def __setattr__(self,k,v):raise AttributeError("immutable refresh plan")
    def __delattr__(self,k):raise AttributeError("immutable refresh plan")
    def __reduce__(self):raise TypeError("refresh plans are process-local")


def _role_signature(binding,world,role,m):
    m.charge()
    r=world.schema[role]
    role_type=binding.read_fn.__globals__.get("Role")
    if type(r) is not role_type or r.name!=role or type(r.functional) is not bool:
        raise _Invalid("invalid_current_role_type")
    return r.domain,r.target,r.functional


def _entity_type(world,entity,m):
    m.charge()
    if entity not in world.entities:raise _Invalid("missing_guard_entity")
    return world.entities[entity]


def _freeze_groups(groups,m):
    frozen={}
    for key,ids in groups.items():
        m.charge(1+len(ids));frozen[key]=tuple(ids)
    return MappingProxyType(frozen)


def prepare_catalog_refresh(catalog,budget=CatalogBudget()):
    """Pay once for reusable structural incidence and exact prior signatures."""
    m=_Meter(budget)
    try:
        m.charge()
        if type(catalog) is not LawCatalog:raise _Invalid("issued_catalog_required")
        b=catalog._binding;w=catalog._world
        _pin_current(b,w,catalog.pin,m)
        if catalog.pin.law_count>budget.max_catalog_laws:raise _Limit("catalog_shape_limit")
        keys={};roles={};guards={};pins=set()
        for d in catalog._declarations:
            m.charge();keys[d.key]=d
            # A role may repeat in a path; one dependent is sufficient.
            deps=(d.head,*d.path,*((d.guard[0],) if d.guard else ()))
            m.charge(len(deps))
            for role in set(deps):
                m.charge();roles.setdefault(role,[]).append(d.key)
            if d.guard:
                m.charge();guards.setdefault(d.guard[1],[]).append(d.key)
            for pair in d.fit_versions:
                m.charge();pins.add(pair)
        role_signatures={p:_role_signature(b,w,p,m) for p in roles}
        guard_types={g:_entity_type(w,g,m) for g in guards}
        fit_pairs=m.sort(pins)
        # Reuse actual catalog index if available; otherwise build it once.
        if catalog._by_head is None:
            indexed=LawCatalog(b,w,catalog.pin,catalog._declarations,
                              _index(catalog._declarations,m),_token=_ISSUE_TOKEN)
        else:indexed=catalog
        plan=RefreshPlan(indexed,MappingProxyType(keys),_freeze_groups(roles,m),
                         _freeze_groups(guards,m),MappingProxyType(role_signatures),
                         MappingProxyType(guard_types),fit_pairs,_token=_REFRESH_TOKEN)
        return RefreshIssue("prepared","exact_declaration_incidence",plan,m.work)
    except _Limit as e:return RefreshIssue("deferred",str(e),None,m.work)
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:
        return RefreshIssue("refused",str(e),None,m.work)


def _same_declaration(old,new,m):
    # Precharge exact comparison of all scalar/declaration fields. Not merely
    # hash equality. Raw law shape and actual type already checked by _declare.
    m.charge(2+len(new.path)+len(new.sources)+2*len(new.fit_versions)
             +(2 if new.guard else 0))
    return old==new


def refresh_catalog_exact(plan,world,laws,pin,budget=CatalogBudget()):
    """Return a new current handle or no handle; never mutate the old one.

    A caller changing the catalog content (including explicit fit re-pinning)
    must use fresh issuance. A caller changing role signatures may retain
    unchanged structural indexes only after all affected laws typecheck against
    the current exact Map. Every declared law remains in the catalog.
    """
    m=_Meter(budget);num=nr=ng=na=0
    def fail(status,reason):
        return CatalogRefresh(status,reason,None,None,m.work,num,nr,ng,na)
    try:
        m.charge()
        if type(plan) is not RefreshPlan:raise _Invalid("prepared_refresh_plan_required")
        old=plan._catalog;b=old._binding
        _pin_current(b,old._world,old.pin,m)
        _pin_current(b,world,pin,m)
        m.charge(2)
        if pin.owner!=old.pin.owner or pin.context!=old.pin.context:
            raise _Invalid("foreign_owner_or_context")
        if type(laws) is not tuple or len(laws)!=pin.law_count:
            raise _Invalid("catalog_cardinality_mismatch")
        if len(laws)>budget.max_catalog_laws:raise _Limit("catalog_shape_limit")
        if pin.catalog_digest!=old.pin.catalog_digest or pin.law_count!=old.pin.law_count:
            return fail("rebuild_required","catalog_declaration_snapshot_changed")
        # No sorting or digest trust: exact raw declaration equality against
        # retained independently admitted inventory, uniqueness and cardinality.
        seen=set()
        for law in laws:
            d=_declare(law,b.law_type,m)
            m.charge()
            if d.key in seen or d.key not in plan._keys:
                raise _Invalid("duplicate_or_unknown_declaration_key")
            seen.add(d.key)
            if not _same_declaration(plan._keys[d.key],d,m):
                raise _Invalid("catalog_content_mismatch")
            num+=1
        if len(seen)!=len(plan._keys):raise _Invalid("incomplete_catalog_inventory")
        # Check all current referenced roles and guard entity types; changes
        # require full per-law type validation of every affected declaration.
        changed=set();roles={};guards={}
        for p,old_sig in plan._role_signatures.items():
            current=_role_signature(b,world,p,m);nr+=1;roles[p]=current
            m.charge()
            if current!=old_sig:
                deps=plan._role_dependents[p];m.charge(len(deps));changed.update(deps)
        for g,old_type in plan._guard_types.items():
            current=_entity_type(world,g,m);ng+=1;guards[g]=current
            m.charge()
            if current!=old_type:
                deps=plan._guard_dependents[g];m.charge(len(deps));changed.update(deps)
        # No ordering dependence of validity. Sort for reproducibility.
        for key in m.sort(changed):
            _validate_type(world,plan._keys[key],m);na+=1
        # Current fit pin diagnostics, not filtering or re-pinning. Selection
        # independently checks each reachable law pin, as usual.
        stale=[]
        for scope,version in plan._fit_pairs:
            m.charge()
            if world.scope_versions.get(scope)!=version:stale.append((scope,version))
        catalog=LawCatalog(b,world,pin,old._declarations,old._by_head,_token=_ISSUE_TOKEN)
        current=RefreshPlan(catalog,plan._keys,plan._role_dependents,plan._guard_dependents,
                            MappingProxyType(roles),MappingProxyType(guards),plan._fit_pairs,
                            _token=_REFRESH_TOKEN)
        return CatalogRefresh("refreshed","exact_current_declaration_inventory",catalog,current,m.work,
                              num,nr,ng,na,tuple(stale))
    except _Limit as e:return fail("deferred",str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:return fail("refused",str(e))
