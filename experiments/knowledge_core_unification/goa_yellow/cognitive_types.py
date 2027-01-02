"""Shared lightweight public intent/result types for full and explicit fast menus.
Imported aliases preserve identical in-process type identity across menus.
No graph solver, native module, learner, or tests imported here.
"""
from dataclasses import dataclass
from typing import Any
from .proofs import Query
from .law_catalog import CatalogPin, LawCatalog
from .fact_dispatch import FactOnlyQuery
from .resource_math import resource_cap

@dataclass(frozen=True)
class ResourceHint:
    """Explicit caller hint, not an authenticated native chemistry receipt."""
    owner: str
    generation: str
    atp_q8: int
    ado_q8: int

    def limit(self,base:int,owner:str,generation:str):
        if (type(self.owner) is not str or type(self.generation) is not str
                or type(owner) is not str or type(generation) is not str
                or self.owner!=owner or self.generation!=generation):
            raise ValueError('foreign or stale resource hint')
        return resource_cap(base,atp_q8=self.atp_q8,ado_q8=self.ado_q8)


@dataclass(frozen=True)
class RelationIntent:
    owner: str
    generation: str
    context: str
    query: Query
    laws: tuple=()
    audit_laws: bool=False
    mode: str='strict_path'

    def __post_init__(self):
        if self.mode not in ('strict_path','hkb_visible','support_scalar','support_masked','support_blockers','obligation_plan') or type(self.audit_laws) is not bool:
            raise ValueError('invalid relation mode')
        if self.mode!='strict_path' and (not self.laws or self.query.object is not None):
            raise ValueError('HKB/source-support read requires declared laws and unfiltered head')


@dataclass(frozen=True)
class ObservationIntent:
    """Explicit observed current slot. Never audits or derives logical laws."""
    pin: CatalogPin
    catalog: LawCatalog
    query: FactOnlyQuery
    raw_audit: bool=False
    laws: tuple|None=None

    def __post_init__(self):
        if (type(self.pin) is not CatalogPin or type(self.catalog) is not LawCatalog
                or type(self.query) is not FactOnlyQuery or self.query.intent!='observed_fact_only'
                or type(self.raw_audit) is not bool or (self.raw_audit and type(self.laws) is not tuple)):
            raise ValueError('explicit current observation intent required')


OBSERVED_SUFFICIENT_OBJECTIVE='observed_sufficient_else_conditional'

@dataclass(frozen=True)
class ObservedSufficientTask:
    """Explicit single functional answer; complete conditional only on missing."""
    pin: CatalogPin
    laws: tuple
    query: Query
    objective: str
    def __post_init__(self):
        if (type(self.pin) is not CatalogPin or type(self.laws) is not tuple or type(self.query) is not Query
                or self.query.object is not None or type(self.objective) is not str
                or self.objective!=OBSERVED_SUFFICIENT_OBJECTIVE):
            raise ValueError('explicit single answer observed-sufficient objective required')

# Preserve standalone intent identity without eagerly loading its implementation.
ObservedSufficientTask.__module__ = __package__ + '.observed_sufficient'


@dataclass(frozen=True)
class GraphWork:
    extraction: int=0
    verification: int=0
    record_pair: int=0
    graph_build_reserved: int=0
    graph_build_work: int=0
    grouping_work: int=0
    group_verification_work: int=0
    search: int=0
    witness_audit_reserved: int=0
    witness_audit_work: int=0

    @property
    def total(self):
        return self.extraction+self.verification+self.record_pair+self.graph_build_work+self.grouping_work+self.group_verification_work+self.search+self.witness_audit_work


@dataclass(frozen=True)
class CognitiveResult:
    purpose: str
    owner: str
    generation: str
    context: str
    base_budget: int
    effective_budget: int
    status: str
    reason: str
    result: Any=None
    view_digest: str|None=None
    work: GraphWork|None=None
    relation_work: int=0
    independently_certified: bool=False
    # No GOA result can directly create knowledge or authorize physical readout.
    execution_permitted: bool=False
    query_view: Any=None
    pair_evidence: Any=None
    view_verification: Any=None
    cost_scope: str='pooled_declared'
    audit_receipt: Any=None
    group_audit_receipt: Any=None

    @property
    def charged(self):return self.relation_work if self.work is None else self.work.total


# Preserve the original public module identity, including stock-resource
# intent fingerprints that hash type.__module__ and legacy pickle paths.
# Explicit pickle/serialization may load the full public module to resolve
# that historic path; an ordinary fast read never does.
for _public_type in (ResourceHint, RelationIntent, ObservationIntent, GraphWork, CognitiveResult):
    _public_type.__module__ = __package__ + '.cognitive_menu'
del _public_type
