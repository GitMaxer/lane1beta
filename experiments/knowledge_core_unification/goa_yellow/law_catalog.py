"""Caller-authorized, complete typed law catalog for bounded nested GOA.

The pinned HKB Map owns observations; it does not own a catalogue of Laws.
Completeness is explicitly supplied by the caller, never inferred from a hash
or extracted facts. A same-process immutable catalog indexes declarations only,
not observations/geometry. Relevant closure includes every competitor and its
intensional body dependencies, irrespective of guard truth at the root subject.
Guard tests remain observed and grounded in the proof engine. A selected stale
law or structural recursion refuses; neither is silently dropped. Unrelated
stale/cyclic laws are permitted because they cannot affect this exact closure.
"""
from collections import deque
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from types import MappingProxyType

from .hkb_direct import HKBReadBinding, PINNED_CORE_SHA256, _binding_current
from .extraction import _local_component_types,_require_role

MAX_CATALOG = 4096
MAX_SELECTED = 32
MAX_ROLES = 4096
MAX_TEXT = 1024
MAX_DECL_FIELDS = 256
MAX_WORK = 10_000_000


@dataclass(frozen=True)
class CatalogBudget:
    max_work_units: int = 100000
    max_catalog_laws: int = 1024
    max_selected_laws: int = MAX_SELECTED
    max_dependency_roles: int = MAX_ROLES
    max_dependency_depth: int = 16

    def __post_init__(self):
        if any(type(x) is not int or x < 0 for x in vars(self).values()):
            raise ValueError("nonnegative catalog caps required")
        if (self.max_work_units > MAX_WORK or self.max_catalog_laws > MAX_CATALOG
                or self.max_selected_laws > MAX_SELECTED
                or self.max_dependency_roles > MAX_ROLES or self.max_dependency_depth > 64):
            raise ValueError("catalog hard cap")


@dataclass(frozen=True, order=True)
class LawDeclaration:
    key: str
    head: str
    path: tuple
    guard: tuple | None
    sources: tuple
    fit_versions: tuple

    def materialize(self, law_type):
        return law_type(self.key, self.path, self.head, self.guard,
                        self.sources, self.fit_versions)


@dataclass(frozen=True)
class CatalogPin:
    owner: str
    generation: str
    context: str
    scope_version: str
    catalog_digest: str
    law_count: int
    source_sha256: str = PINNED_CORE_SHA256


@dataclass(frozen=True)
class LawSelection:
    status: str
    reason: str
    pin: CatalogPin
    predicate: str
    declarations: tuple[LawDeclaration, ...]
    dependency_roles: tuple[str, ...]
    dependency_depth: int
    work_units: int
    complete: bool
    execution_permitted: bool = False

    @property
    def selection_digest(self):
        # Diagnostic binding to exact declaration subset and the full catalog
        # snapshot, NOT independent proof of completeness.
        return sha256(json.dumps((asdict(self.pin),self.predicate,
                                 tuple(asdict(d) for d in self.declarations),
                                 self.dependency_roles,self.dependency_depth,
                                 self.status,self.complete),sort_keys=True,
                                ensure_ascii=False,separators=(",",":")).encode()).hexdigest()

    @property
    def law_digest(self):
        return _digest(self.declarations)

    def materialize(self, binding):
        # A convenience conversion only; not authority or admission.
        if self.status!="selected" or not self.complete:
            raise ValueError("incomplete catalog selection")
        return tuple(d.materialize(binding.law_type) for d in self.declarations)


@dataclass(frozen=True)
class CatalogIssue:
    status: str
    reason: str
    catalog: object | None
    work_units: int


@dataclass(frozen=True)
class SelectionVerification:
    ok: bool
    reason: str
    work_units: int


class _Limit(Exception): pass
class _Invalid(Exception): pass


class _Meter:
    def __init__(self, budget):
        self.budget = budget
        self.work = 0

    def charge(self, n=1):
        if self.work + n > self.budget.max_work_units:
            raise _Limit("catalog_work_limit")
        self.work += n

    def sort(self, values, key=None):
        n = len(values)
        # Precharged comparison-scale upper unit bound; not CPU operations.
        self.charge(n * (1 + n.bit_length()))
        return tuple(sorted(values, key=key))


def _text(x):
    return type(x) is str and 0 < len(x) <= MAX_TEXT and bool(x.strip())


def _digest(decls):
    return sha256(json.dumps(tuple((d.key,d.head,d.path,d.guard,d.sources,d.fit_versions)
                             for d in decls), ensure_ascii=False,
                             separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _declare(law, law_type, m):
    m.charge()
    if type(law) is not law_type:
        raise _Invalid("actual_hkb_law_required")
    if (type(law.path) is not tuple or not 1<=len(law.path)<=4
            or type(law.sources) is not tuple or len(law.sources)>MAX_DECL_FIELDS
            or type(law.fit_versions) is not tuple or len(law.fit_versions)>MAX_DECL_FIELDS
            or (law.guard is not None and (type(law.guard) is not tuple or len(law.guard)!=2))):
        raise _Invalid("law_shape")
    m.charge(2+len(law.path)+len(law.sources)+2*len(law.fit_versions)+(2 if law.guard else 0))
    if (not all(_text(x) for x in (law.key,law.head,*law.path,*law.sources))
            or law.head in law.path or (law.guard and
                (not all(_text(x) for x in law.guard) or law.guard[0]==law.head))
            or any(type(p) is not tuple or len(p)!=2 or not all(_text(x) for x in p)
                   for p in law.fit_versions)):
        raise _Invalid("law_declaration")
    return LawDeclaration(law.key,law.head,law.path,law.guard,law.sources,law.fit_versions)


def _validate_type(world,d,m):
    m.charge()
    role_type,_=_local_component_types(world)
    head=_require_role(world.schema[d.head],d.head,role_type)
    kind=head.domain
    if type(head.functional) is not bool: raise _Invalid("invalid_role")
    if d.guard:
        m.charge(2);g=_require_role(world.schema[d.guard[0]],d.guard[0],role_type)
        if not g.functional or g.domain!=kind or g.target!=world.entities.get(d.guard[1]):
            raise _Invalid("invalid_guard_type")
    for p in d.path:
        m.charge();r=_require_role(world.schema[p],p,role_type)
        if r.domain!=kind or type(r.functional) is not bool:raise _Invalid("invalid_path_type")
        kind=r.target
    if kind!=head.target:raise _Invalid("invalid_head_type")


def _pin_current(binding,world,pin,m):
    m.charge(6)
    if (type(binding) is not HKBReadBinding or not _binding_current(binding)
            or binding.source_sha256!=PINNED_CORE_SHA256 or type(world) is not binding.map_type
            or type(pin) is not CatalogPin or pin.source_sha256!=PINNED_CORE_SHA256
            or not _text(pin.owner) or not _text(pin.context)
            or pin.generation!=world.version
            or pin.scope_version!=world.scope_versions.get(pin.context,"")
            or type(pin.law_count) is not int or pin.law_count<0
            or type(pin.catalog_digest) is not str or len(pin.catalog_digest)!=64):
        raise _Invalid("stale_or_invalid_catalog_pin")


def _catalog_declarations(binding,world,laws,pin,m):
    _pin_current(binding,world,pin,m)
    if type(laws) is not tuple or len(laws)!=pin.law_count:
        raise _Invalid("catalog_cardinality_mismatch")
    if len(laws)>m.budget.max_catalog_laws:
        raise _Limit("catalog_shape_limit")
    ds=[];ids=set()
    for law in laws:
        d=_declare(law,binding.law_type,m)
        m.charge()
        if d.key in ids: raise _Invalid("duplicate_law_key")
        ids.add(d.key)
        _validate_type(world,d,m)
        ds.append(d)
    ds=m.sort(ds,key=lambda d:d.key)
    m.charge(sum(1+len(d.path)+len(d.sources)+len(d.fit_versions)+int(d.guard is not None) for d in ds))
    if _digest(ds)!=pin.catalog_digest:raise _Invalid("catalog_digest_mismatch")
    return ds


def caller_catalog_pin(binding,world,laws,*,owner,context,budget=CatalogBudget()):
    """Convenience for caller preparing a complete authority snapshot.

    Authority is the caller's explicit complete tuple, not this digest. This
    helper meters creation and returns pin + charged units; issuance performs
    its own independent validation against that pin. The benchmark charges both
    when constructing a fresh authorization snapshot.
    """
    m=_Meter(budget)
    if type(binding) is not HKBReadBinding or type(world) is not binding.map_type:
        raise ValueError("actual HKB required")
    if type(laws) is not tuple or len(laws)>budget.max_catalog_laws:raise ValueError("catalog shape")
    try:
        ds=m.sort([_declare(l,binding.law_type,m) for l in laws],key=lambda d:d.key)
        m.charge(sum(1+len(d.path)+len(d.sources)+len(d.fit_versions)+int(d.guard is not None) for d in ds))
        return CatalogPin(owner,world.version,context,world.scope_versions.get(context,""),
                          _digest(ds),len(ds)),m.work
    except (_Limit,_Invalid) as e:
        raise ValueError(str(e)) from e


def _index(ds,m):
    out={}
    for d in ds:
        m.charge()
        out.setdefault(d.head,[]).append(d)
    for k,v in out.items():
        m.charge(1+len(v))
        out[k]=tuple(v)
    return MappingProxyType(out)


def _closure(world,by_head,predicate,m):
    m.charge()
    if not _text(predicate) or predicate not in world.schema:raise _Invalid("unknown_query_role")
    b=m.budget;pending=deque([predicate]);seen={predicate};selected=[]
    while pending:
        h=pending.popleft();m.charge()
        competitors=by_head.get(h,())
        if len(competitors)>b.max_selected_laws-len(selected):raise _Limit("selected_law_limit")
        for d in competitors:
            m.charge()
            for s,v in d.fit_versions:
                m.charge()
                if world.scope_versions.get(s)!=v:raise _Invalid("stale_reachable_law")
            selected.append(d)
            for p in d.path:
                m.charge()
                if p not in seen:
                    if len(seen)>=b.max_dependency_roles:raise _Limit("dependency_role_limit")
                    pending.append(p);seen.add(p)
    if len(seen)>b.max_dependency_roles: raise _Limit("dependency_role_limit")
    # Independent depth/cycle check over selected directed relation dependency
    # graph (guard roles are observation-only; don't activate their laws).
    indeg={p:0 for p in seen};parents={}
    m.charge(len(seen))
    for d in selected:
        for p in d.path:
            m.charge();indeg[d.head]+=1;parents.setdefault(p,[]).append(d.head)
    leaves=deque(p for p,n in indeg.items() if not n);m.charge(len(seen))
    depths={};count=0;depth=0
    while leaves:
        p=leaves.popleft();m.charge();count+=1
        z=depths.setdefault(p,0)
        depth=max(depth,z)
        if z>b.max_dependency_depth:raise _Limit("dependency_depth_limit")
        for h in parents.get(p,()):
            m.charge();depths[h]=max(depths.get(h,0),z+1);indeg[h]-=1
            if not indeg[h]:leaves.append(h)
    if count!=len(seen):raise _Invalid("reachable_law_cycle")
    return m.sort(selected,key=lambda d:d.key),m.sort(seen),depth


_ISSUE_TOKEN=object()


class LawCatalog:
    """Trusted local snapshot handle, not a serializable authorization token."""
    __slots__=("_binding","_world","_pin","_declarations","_by_head","_sealed")

    def __init__(self,binding,world,pin,declarations,by_head,*,_token=None):
        if _token is not _ISSUE_TOKEN:raise ValueError("use validated catalog issuance")
        object.__setattr__(self,"_binding",binding)
        object.__setattr__(self,"_world",world)
        object.__setattr__(self,"_pin",pin)
        object.__setattr__(self,"_declarations",declarations)
        object.__setattr__(self,"_by_head",by_head)
        object.__setattr__(self,"_sealed",True)

    def __reduce__(self):raise TypeError("catalog handles are process-local")
    def __setattr__(self,k,v): raise AttributeError("immutable catalog")
    def __delattr__(self,k): raise AttributeError("immutable catalog")

    @property
    def pin(self):return self._pin

    def select(self,world,pin,predicate,budget=CatalogBudget()):
        m=_Meter(budget)
        def fail(status,reason):
            return LawSelection(status,reason,pin,predicate,(),(),0,m.work,False)
        try:
            m.charge(2)
            if world is not self._world or pin!=self._pin:raise _Invalid("foreign_catalog_snapshot")
            _pin_current(self._binding,world,pin,m)
            if pin.law_count>budget.max_catalog_laws:raise _Limit("catalog_shape_limit")
            by_head=self._by_head if self._by_head is not None else _index(self._declarations,m)
            ds,roles,depth=_closure(world,by_head,predicate,m)
            return LawSelection("selected","complete_authorized_dependency_closure",pin,predicate,
                                ds,roles,depth,m.work,True)
        except _Limit as e:return fail("deferred",str(e))
        except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:return fail("refused",str(e))


def issue_law_catalog(binding,world,laws,pin,budget=CatalogBudget(),*,indexed=True):
    """All declarations validated before any selection can be emitted."""
    m=_Meter(budget)
    try:
        if type(indexed) is not bool:raise _Invalid("invalid_catalog_index_mode")
        ds=_catalog_declarations(binding,world,laws,pin,m)
        by_head=_index(ds,m) if indexed else None
        return CatalogIssue("issued","complete_authorized_catalog",
                            LawCatalog(binding,world,pin,ds,by_head,_token=_ISSUE_TOKEN),m.work)
    except _Limit as e:return CatalogIssue("deferred",str(e),None,m.work)
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:return CatalogIssue("refused",str(e),None,m.work)


def select_laws_scan(binding,world,laws,pin,predicate,budget=CatalogBudget()):
    """Strong cold all-law scan: validate once, then local indexed closure."""
    issued=issue_law_catalog(binding,world,laws,pin,budget)
    if issued.catalog is None:
        return LawSelection(issued.status,issued.reason,pin,predicate,(),(),0,issued.work_units,False)
    result=issued.catalog.select(world,pin,predicate,replace(budget,max_work_units=budget.max_work_units-issued.work_units))
    return replace(result,work_units=result.work_units+issued.work_units)


def verify_selection_scan(binding,world,laws,pin,result,*,expected_predicate,budget=CatalogBudget()):
    """Independent raw full catalog verifier of external selection receipt.

    Uses repeated independent declaration scan until role closure stabilizes,
    rather than trusting the handle/index/returned closure/digest. Refuses
    external stale pin, malformed catalog, missing competitors and extra laws.
    This is costlier than trusted indexed selection and charged separately.
    """
    m=_Meter(budget)
    try:
        ds=_catalog_declarations(binding,world,laws,pin,m)
        m.charge(2)
        if (type(result) is not LawSelection or result.pin!=pin
                or result.status!="selected" or not result.complete or result.execution_permitted
                or result.predicate!=expected_predicate or result.predicate not in world.schema):raise _Invalid("selection_pin_or_status")
        if (type(result.declarations) is not tuple or len(result.declarations)>budget.max_selected_laws
                or type(result.dependency_roles) is not tuple or len(result.dependency_roles)>budget.max_dependency_roles):
            raise _Limit("selection_shape")
        roles={result.predicate};matched={};changed=True
        while changed:
            changed=False
            for d in ds:
                m.charge()
                if d.head not in roles or d.key in matched:continue
                if len(matched)>=budget.max_selected_laws:raise _Limit("selected_law_limit")
                for s,v in d.fit_versions:
                    m.charge()
                    if world.scope_versions.get(s)!=v:raise _Invalid("stale_reachable_law")
                matched[d.key]=d;changed=True
                for p in d.path:
                    m.charge();roles.add(p)
                    if len(roles)>budget.max_dependency_roles:raise _Limit("dependency_role_limit")
        expected=m.sort(tuple(matched.values()),key=lambda d:d.key)
        expected_roles=m.sort(roles)
        m.charge(len(expected)+len(expected_roles))
        if expected!=result.declarations or expected_roles!=result.dependency_roles:raise _Invalid("incomplete_or_foreign_dependency_closure")
        # Independent topological elimination, exact declared depth check.
        deps={p:set() for p in roles};m.charge(len(roles))
        for d in matched.values():
            m.charge(len(d.path));deps[d.head].update(d.path)
        depths={};depth=0
        while deps:
            m.charge(len(deps));ready=tuple(p for p,s in deps.items() if not s)
            if not ready:raise _Invalid("reachable_law_cycle")
            for p in ready:del deps[p];depths.setdefault(p,0)
            for p,s in deps.items():
                m.charge(len(ready))
                for q in ready:
                    if q in s:s.remove(q);depths[p]=max(depths.get(p,0),depths[q]+1)
            depth=max(depth,max(depths[p] for p in ready))
            if depth>budget.max_dependency_depth:raise _Limit("dependency_depth_limit")
        if depth!=result.dependency_depth:raise _Invalid("dependency_depth_mismatch")
        return SelectionVerification(True,"complete_authorized_closure",m.work)
    except _Limit as e:return SelectionVerification(False,str(e),m.work)
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:return SelectionVerification(False,str(e),m.work)


@dataclass(frozen=True)
class CatalogNestedRead:
    selection: LawSelection
    nested: object | None
    work_units: int
    status: str
    reason: str
    execution_permitted: bool = False
    write_permitted: bool = False


def nested_from_catalog(catalog,world,pin,query,*,total_work_units,
                        catalog_budget=CatalogBudget(),nested_budget=None,
                        cold_laws=None,binding=None,memoize=True,shared_prefix=False):
    """Select a complete catalog subset, then run genuine bounded nested GOA.

    Only a trusted local catalog handle can be used, or caller's complete
    freshly admitted cold catalog (strong scan comparator). The engine's
    selection receipt binds the entire snapshot and selected subset. No
    positive result if selection/materialization cannot finish. All observed
    guard tests, conflicts and alternatives are evaluated by nested_reason,
    not guessed by the index. The engine is still conditional reasoning,
    not a native/HKB verification authority. Upstream witness replay remains
    a separate acceptance step.
    """
    from .nested_reasoning import nested_reason,NestedBudget
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:
        raise ValueError("bounded total work required")
    if nested_budget is None:nested_budget=NestedBudget()
    cb=replace(catalog_budget,max_work_units=min(catalog_budget.max_work_units,total_work_units),
               max_selected_laws=min(catalog_budget.max_selected_laws,nested_budget.max_laws))
    if cold_laws is None:
        if type(catalog) is not LawCatalog:raise ValueError("issued catalog handle required")
        binding=catalog._binding
        selected=catalog.select(world,pin,query.predicate,cb)
    else:
        if catalog is not None or type(binding) is not HKBReadBinding:
            raise ValueError("cold selection requires actual binding and explicit complete laws")
        selected=select_laws_scan(binding,world,cold_laws,pin,query.predicate,cb)
    work=selected.work_units
    if not selected.complete:
        return CatalogNestedRead(selected,None,work,selected.status,selected.reason)
    # Materialization + digest output is bounded and explicitly charged.
    reserve=2+sum(3+len(d.path)+len(d.sources)+len(d.fit_versions)+int(d.guard is not None)
                  for d in selected.declarations)+len(selected.dependency_roles)
    if reserve>total_work_units-work:
        return CatalogNestedRead(selected,None,work,"deferred","materialization_work_limit")
    work+=reserve
    laws=selected.materialize(binding)
    nb=replace(nested_budget,max_work_units=min(nested_budget.max_work_units,total_work_units-work))
    result=nested_reason(world,query,laws,owner=pin.owner,context=pin.context,
                         expected_generation=pin.generation,expected_scope_version=pin.scope_version,
                         expected_law_digest=selected.law_digest,selection_digest=selected.selection_digest,
                         budget=nb,memoize=memoize,shared_prefix=shared_prefix)
    return CatalogNestedRead(selected,result,work+result.work,result.status,result.reason)
