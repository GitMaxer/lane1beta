"""Bound the actual upstream HKB Ultimate read operator without replacing it.

The injected upstream function is source-pinned to the known HKB release.
Only externally visible Map operations, exposed/captured rows and validation
are metered here. HKB's internal branch construction, set operations and
Trace/Answer materialization are NOT a GOA logical-work meter. A branch-state
cap and an upper bound on result shape constrain that work, not its exact
operation count. The actual HKB Answer and support/independence semantics
remain upstream authority.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import CodeType, FunctionType
import inspect
import sys
from weakref import WeakValueDictionary

from .extraction import (EdgeRef, SlotEvidence, StaleSnapshot, _edge, _name, _slot_status,
                         NoncanonicalHKBComponent, _require_role, _checked_hkb_law)

PINNED_CORE_SHA256 = "68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998"
# Process-local issuance identity, not a second memory or a trust boundary
# against arbitrary Python execution. Weak values cannot retain dead bindings.
_ISSUED_BINDINGS = WeakValueDictionary()


def _nested(code, *names):
    for name in names:
        code = next((c for c in code.co_consts
                     if isinstance(c, CodeType) and c.co_name==name), None)
        if code is None:
            raise ValueError("unexpected upstream core structure")
    return code


def _same_code(a,b):
    # Compare executable code structure against the pinned source compiled by
    # this interpreter. Ignore filenames/line tables, not names or constants.
    if not isinstance(a,CodeType) or not isinstance(b,CodeType):
        return False
    attrs=("co_code","co_names","co_varnames","co_freevars","co_cellvars",
           "co_argcount","co_posonlyargcount","co_kwonlyargcount","co_flags")
    if any(getattr(a,k)!=getattr(b,k) for k in attrs):
        return False
    if len(a.co_consts)!=len(b.co_consts):
        return False
    for x,y in zip(a.co_consts,b.co_consts):
        if isinstance(x,CodeType) or isinstance(y,CodeType):
            if not _same_code(x,y):
                return False
        elif (type(x) is not type(y) or x!=y):
            return False
    return True


@dataclass(frozen=True)
class HKBReadBinding:
    read_fn: object
    source_sha256: str
    map_type: type
    law_type: type
    answer_type: type
    trace_type: type
    code_pins: tuple[CodeType, ...] = ()
    # Binding checks the exact pinned file + executable functions at binding
    # time; caller still owns/trusts this local immutable HKB runtime.


def bind_hkb_read(read_fn) -> HKBReadBinding:
    """Bind the caller-supplied actual upstream read, not code copied into GOA."""
    if not isinstance(read_fn,FunctionType) or read_fn.__name__!="read":
        raise ValueError("actual upstream HKB read function required")
    source=inspect.getsourcefile(read_fn)
    if not source:
        raise ValueError("HKB source pin unavailable")
    raw=Path(source).read_bytes()
    if sha256(raw).hexdigest()!=PINNED_CORE_SHA256:
        raise ValueError("unapproved HKB core source hash")
    compiled=compile(raw,source,"exec",dont_inherit=True,optimize=sys.flags.optimize)
    gl=read_fn.__globals__
    for name,fn in (("read",read_fn),("inspect",gl.get("inspect")),("_clash",gl.get("_clash"))):
        if not isinstance(fn,FunctionType) or not _same_code(fn.__code__,_nested(compiled,name)):
            raise ValueError("upstream HKB executable differs from pinned source")
    m=gl.get("Map")
    if not isinstance(m,type):
        raise ValueError("upstream Map type unavailable")
    for name in ("lookup","check"):
        fn=getattr(m,name,None)
        if not isinstance(fn,FunctionType) or not _same_code(fn.__code__,_nested(compiled,"Map",name)):
            raise ValueError("upstream Map method differs from pinned source")
    kinds=(gl.get("Law"),gl.get("Answer"),gl.get("Trace"))
    if any(not isinstance(cls,type) for cls in kinds):
        raise ValueError("upstream Law/Answer/Trace type unavailable")
    pins=(read_fn.__code__,gl["inspect"].__code__,gl["_clash"].__code__,
          m.lookup.__code__,m.check.__code__)
    binding=HKBReadBinding(read_fn,PINNED_CORE_SHA256,m,*kinds,pins)
    _ISSUED_BINDINGS[id(binding)]=binding
    return binding


def _binding_current(binding):
    try:
        if (type(binding) is not HKBReadBinding or binding.source_sha256!=PINNED_CORE_SHA256 or
                _ISSUED_BINDINGS.get(id(binding)) is not binding):
            return False
        fn=binding.read_fn
        gl=fn.__globals__
        actual=(fn.__code__,gl["inspect"].__code__,gl["_clash"].__code__,
                binding.map_type.lookup.__code__,binding.map_type.check.__code__)
        return (len(binding.code_pins)==len(actual) and
                all(x is y for x,y in zip(binding.code_pins,actual)) and
                gl["Map"] is binding.map_type and gl["Law"] is binding.law_type and
                gl["Answer"] is binding.answer_type and gl["Trace"] is binding.trace_type)
    except (AttributeError,KeyError,TypeError):
        return False


@dataclass(frozen=True)
class DirectBudget:
    max_laws: int = 16
    max_states_per_law: int = 128
    max_lookups: int = 128
    max_rows_exposed: int = 512
    max_rows_per_slot: int = 128
    max_trace_refs: int = 2048
    max_visible_units: int = 2**63-1

    def __post_init__(self):
        if any(type(x) is not int or x<0 for x in vars(self).values()):
            raise ValueError("nonnegative integer direct-read limits required")
        # Hard safety shape bounds independent of logical counters.
        if (self.max_laws>64 or self.max_states_per_law>1024 or
                self.max_rows_per_slot>1024 or self.max_trace_refs>65536 or
                self.max_lookups>4096 or self.max_rows_exposed>65536 or
                self.max_laws*self.max_states_per_law*(5+self.max_rows_per_slot)>2_000_000):
            raise ValueError("direct-read shape caps exceeded")


@dataclass(frozen=True)
class DirectCost:
    declared_type_units: int = 0
    schema_reads: int = 0
    scope_pin_reads: int = 0
    lookup_calls: int = 0
    rows_exposed: int = 0
    capture_rows_checked: int = 0
    trace_checks: int = 0
    trace_rows_checked: int = 0

    @property
    def map_visible_units(self):
        return (self.declared_type_units+self.schema_reads+self.scope_pin_reads+
                self.lookup_calls+self.rows_exposed+self.capture_rows_checked)

    @property
    def validation_units(self):
        return self.trace_checks+self.trace_rows_checked

    @property
    def visible_units(self):
        return self.map_visible_units+self.validation_units


@dataclass(frozen=True)
class DirectHKBRead:
    owner: str
    generation: str
    context: str
    scope_version: str
    source_sha256: str
    status: str  # returned | deferred | refused
    reason: str
    answer: object | None
    observations: tuple[EdgeRef, ...]
    slots: tuple[SlotEvidence, ...]
    cost: DirectCost
    branch_state_limit_per_law: int
    trace_count_upper_bound: int
    trace_row_reference_upper_bound: int
    internal_proof_metered: bool = False
    execution_permitted: bool = False


class _Limit(Exception):
    pass


class _Counters:
    def __init__(self,budget):
        self.budget=budget
        self.values={k:0 for k in vars(DirectCost())}
        self.work=0
    def ensure(self,units):
        if self.work+units>self.budget.max_visible_units:
            raise _Limit("visible_work_budget")
    def charge(self,key,n=1):
        self.ensure(n)
        self.values[key]+=n
        self.work+=n


class _BoundMapping:
    """Only indexed reads are exposed, never iteration of owner schema."""
    def __init__(self,data,meter,key,role_type=None):
        self.data,self.meter,self.key,self.role_type=data,meter,key,role_type
    def __getitem__(self,k):
        self.meter.charge(self.key)
        return _require_role(self.data[k],k,self.role_type)
    def get(self,k,default=None):
        self.meter.charge(self.key)
        return _require_role(self.data.get(k,default),k,self.role_type)


class _MapFacade:
    def __init__(self,world,scope,subject,budget,meter,role_type,fact_type):
        self._world=world
        self._scope=scope
        self._subject=subject
        self._budget=budget
        self._meter=meter
        self._role_type,self._fact_type=role_type,fact_type
        self.version=world.version
        self.scope_version=world.scope_versions.get(scope,"")
        self.schema=_BoundMapping(world.schema,meter,"schema_reads",role_type)
        self.scope_versions=_BoundMapping(world.scope_versions,meter,"scope_pin_reads")
        self.slots={}
        self.observations={}

    def check(self,law,subject):
        if subject!=self._subject:
            raise ValueError("upstream query subject changed")
        # Declared type-check reservation, not the exact internal Map.check
        # operation count. The actual HKB method performs the validation.
        self._meter.charge("declared_type_units",
                           2+len(law.path)+(2 if law.guard is not None else 0))
        return _checked_hkb_law(self._world,law,subject,self._role_type)

    def lookup(self,scope,subject,role):
        if scope!=self._scope:
            raise ValueError("upstream lookup left requested scope")
        m=self._meter
        b=self._budget
        if m.values["lookup_calls"]>=b.max_lookups:
            raise _Limit("lookup_budget")
        m.charge("lookup_calls")
        rows=self._world.lookup(scope,subject,role)
        if type(rows) is not tuple:
            raise ValueError("upstream Map lookup returned mutable group")
        n=len(rows)
        if n>b.max_rows_per_slot or n>b.max_rows_exposed-m.values["rows_exposed"]:
            raise _Limit("row_exposure_budget")
        key=subject,role
        new=key not in self.slots
        # Capturing a group requires its exact atomic provenance check. Charge
        # visible row exposures plus new capture validation BEFORE iteration.
        # The upstream engine may subsequently iterate these rows many times.
        m.ensure(n+(n+1 if new else 0))
        if new:
            m.charge("schema_reads")
            spec=_require_role(self._world.schema[role],role,self._role_type)
            group=[]
            for row in rows:
                m.charge("capture_rows_checked")
                if type(row) is not self._fact_type:raise NoncanonicalHKBComponent("nonexact_HKB_Fact_type")
                ref=_edge(self._world,row,subject,role,scope,self.scope_version,spec)
                if group and group[-1].id>=ref.id:
                    raise ValueError("noncanonical owner slot")
                if ref.id in self.observations:
                    raise ValueError("duplicate observation across owner slots")
                group.append(ref)
            self.slots[key]=SlotEvidence(subject,role,spec.functional,
                                         _slot_status(group,spec.functional),
                                         tuple(ref.id for ref in group))
            self.observations.update((ref.id,ref) for ref in group)
        m.charge("rows_exposed",n)
        return rows


def direct_hkb_read(binding: HKBReadBinding, world, laws: tuple, context: str,
                    subject: str, budget: DirectBudget, *,owner: str,
                    generation: str, expected_scope_version: str | None=None):
    """Call exact upstream read with bounded Map facade.

    A deferred result never returns a partial Answer even if some laws were
    evaluated before exhaustion. Captured local slots are diagnostic only.
    On a returned result, HKB's own status/Trace/independence flags are
    returned unchanged, not reinterpreted as GOA proof or native authority.
    """
    if (not isinstance(binding,HKBReadBinding) or binding.source_sha256!=PINNED_CORE_SHA256 or
            not _binding_current(binding)):
        raise ValueError("pinned HKB binding required")
    if type(world) is not binding.map_type or not isinstance(budget,DirectBudget):
        raise ValueError("actual pinned HKB Map and direct budget required")
    if not all(map(_name,(owner,generation,context,subject))):
        raise ValueError("owner/generation/context/subject required")
    scope_version=world.scope_versions.get(context,"")
    if world.version!=generation or (expected_scope_version is not None and
                                      expected_scope_version!=scope_version):
        raise StaleSnapshot("generation/scope pin mismatch")
    if type(laws) is not tuple or not laws:
        raise ValueError("explicit upstream Law tuple required")
    if len(laws)>budget.max_laws:
        # Shape refusal before any upstream call.
        bounded_laws=budget.max_laws
    else:
        bounded_laws=len(laws)
    trace_bound=bounded_laws*budget.max_states_per_law
    # HKB Law.path length <=4. A trace contains at most one guard, a path
    # prefix and one bounded conflict/head witness group.
    ref_bound=trace_bound*(5+budget.max_rows_per_slot)
    meter=_Counters(budget)
    role_type=binding.read_fn.__globals__.get("Role");fact_type=binding.read_fn.__globals__.get("Fact")
    if type(role_type) is not type or type(fact_type) is not type:raise ValueError("actual HKB component types unavailable")
    facade=_MapFacade(world,context,subject,budget,meter,role_type,fact_type)

    def finish(status,reason,answer=None,discard=False):
        if world.version!=generation or world.scope_versions.get(context,"")!=scope_version:
            raise StaleSnapshot("generation/scope changed during direct read")
        return DirectHKBRead(owner,generation,context,scope_version,binding.source_sha256,
                             status,reason,answer,() if discard else tuple(facade.observations.values()),
                             () if discard else tuple(facade.slots.values()),DirectCost(**meter.values),
                             budget.max_states_per_law,trace_bound,ref_bound)

    if len(laws)>budget.max_laws or budget.max_states_per_law==0:
        return finish("deferred","law_or_state_budget")
    if any(type(l) is not binding.law_type for l in laws):
        return finish("refused","invalid_upstream_law")
    if budget.max_visible_units==0:
        return finish("deferred","visible_work_budget")
    try:
        answer=binding.read_fn(facade,laws,context,subject,budget=budget.max_states_per_law)
        if type(answer) is not binding.answer_type or type(answer.traces) is not tuple:
            return finish("refused","malformed_upstream_answer")
        if len(answer.traces)>trace_bound:
            return finish("refused","upstream_trace_bound")
        total_refs=0
        # Trace materialization has already occurred upstream. This cap limits
        # what may be independently validated/returned; it is not a preemption
        # of upstream internal proof operations.
        for trace in answer.traces:
            meter.charge("trace_checks")
            if (type(trace) is not binding.trace_type or trace.snapshot!=generation or
                    trace.scope!=context or trace.subject!=subject or trace.law not in laws or
                    type(trace.premises) is not tuple or type(trace.observed) is not tuple):
                return finish("refused","trace_pin_or_type_mismatch")
            total_refs+=len(trace.premises)+len(trace.observed)
            if total_refs>min(budget.max_trace_refs,ref_bound):
                return finish("deferred","trace_reference_budget")
        meter.ensure(total_refs)
        for trace in answer.traces:
            for rows in (trace.premises,trace.observed):
                for fact in rows:
                    meter.charge("trace_rows_checked")
                    # Exact exposed row class before semantic field access.
                    if type(fact) is not fact_type:raise NoncanonicalHKBComponent("nonexact_HKB_Fact_type")
                    # All trace facts must come from actual facade lookup rows.
                    if (fact.key not in facade.observations or world.records.get(fact.key)!=fact):
                        return finish("refused","trace_row_not_current_lookup")
        return finish("returned","upstream_answer",answer)
    except _Limit as exc:
        return finish("deferred",str(exc))
    except NoncanonicalHKBComponent as exc:
        return finish("refused",str(exc),discard=True)
    except (ValueError,TypeError,KeyError,AttributeError):
        return finish("refused","upstream_invalid_request_or_trace")
