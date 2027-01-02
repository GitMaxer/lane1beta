"""One-call strict current nested source qualification, with one base read.

The public external source diagnostic verifier remains unchanged and always
recomputes its strict current base. This function accepts NO previous result,
base, boolean qualification, lease, or serialized authority. It constructs
its own strict unfiltered caller-catalog read once, then producer masks and
independent closed exclusion tables each consume the same internally generated
immutable current local view and exact selected Laws. Positive source witnesses
are independently replayed once, before a final owner/Map/pin check. No
conditional diagnostic is emitted unless BOTH table completeness and actual
current witness verification pass within a single pooled cap.
"""
from dataclasses import dataclass

from .law_catalog import CatalogBudget,MAX_WORK,LawCatalog
from .nested_reasoning import NestedBudget
from .extraction import ExtractionBudget
from .hkb_direct import HKBReadBinding,PINNED_CORE_SHA256,_binding_current
from .qualified_catalog_read import read_qualified_catalog
from .nested_source_independence import (IndependenceBudget,NestedSourceIndependence,
    SourceCandidate,_Index,_support,_Meter as ProducerMeter,_Limit as ProducerLimit,
    _Invalid as ProducerInvalid,_text,verify_source_witnesses)
from .nested_source_fixed import fixed_support
from .nested_source_completeness import (_ClosedSlots,_compute,_Meter as TableMeter,
    _Limit as TableLimit,_Invalid as TableInvalid)


@dataclass(frozen=True)
class FusedSourceQualification:
    status:str
    reason:str
    diagnostic:NestedSourceIndependence|None
    base:object|None
    producer_mode:str
    table_mode:str
    base_work:int
    producer_work:int
    table_work:int
    witness_work:int
    final_work:int
    strict_base_reads:int
    table_relation_states:int
    table_updates:int
    table_dominated_states:int
    positive_witnesses_checked:int
    complete_negative_diagnostics:bool=False
    final_current_pin_verified:bool=False
    hkb_support_qualified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

    @property
    def work_units(self):
        return self.base_work+self.producer_work+self.table_work+self.witness_work+self.final_work


def qualify_nested_sources_once(world,query,*,binding,catalog,pin,laws,total_work_units,
        catalog_budget=CatalogBudget(),nested_budget=NestedBudget(),
        verification_budget=ExtractionBudget(max_work_units=100000,max_seeds=1,max_roles=128,
                max_role_checks=4096,max_lookups=4096,max_rows=4096,max_edges=4096,max_nodes=2048),
        independence_budget=IndependenceBudget(),caller_exclusions=(),pairwise_distinct_leaves=False,
        producer_mode="auto",table_mode="auto_projected_tables",shared_prefix=True):
    """Internal same-call producer + exact independent table + witness check.

    Only this invocation's newly qualified base is shared. External diagnostic
    receipts must use the ordinary replaying public verification API. There is
    no way to supply a previous base/result to this entrypoint.
    """
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:
        raise ValueError("bounded total work required")
    if producer_mode not in ("auto","shared_masks","scalar","fixed_fit_masks","fixed_scalar"):
        raise ValueError("explicit source producer mode required")
    if table_mode not in ("auto_tables","auto_projected_tables","general_tables","scalar_tables",
                         "fixed_tables","fixed_scalar_tables","projected_tables","projected_scalar_tables"):
        raise ValueError("explicit independent table mode required")
    if (type(pairwise_distinct_leaves) is not bool or type(caller_exclusions) is not tuple
            or len(caller_exclusions)>independence_budget.max_groups
            or not all(_text(g) for g in caller_exclusions)
            or len(set(caller_exclusions))!=len(caller_exclusions)):
        raise ValueError("bounded distinct explicit source exclusions required")
    # Exact current actual source binding and immutable catalog are verified
    # by the strict read, then rechecked at final same-call acceptance.
    base=None;bw=pw=tw=vw=fw=0;reads=0;producer_stats=[0,0,0];table_stats=[0,0,0];checked=0
    pm=producer_mode;tm=table_mode;producer_meter=None;table_meter=None
    def finish(status,reason,diagnostic=None,ok=False):
        result=FusedSourceQualification(status,reason,diagnostic,base,pm,tm,bw,pw,tw,vw,fw,
                                        reads,*table_stats,checked,ok,ok)
        if result.work_units>total_work_units:raise AssertionError("single-read source cap exceeded")
        return result
    # Exactly one strict current unfiltered catalog base invocation.
    base=read_qualified_catalog(world,query,binding=binding,catalog=catalog,pin=pin,laws=laws,
              total_work_units=total_work_units,catalog_budget=catalog_budget,nested_budget=nested_budget,
              verification_budget=verification_budget,shared_prefix=shared_prefix)
    bw=base.work_units;reads=1
    if base.status not in ("fact","conditional_derived") or not base.replay_verified:
        return finish("unqualified","unfiltered_base:"+base.reason)
    try:
        # This is local to this invocation; no external base parameter exists.
        local=base.read.nested;selected=base.read.selection
        if local.conflicts or not local.complete:raise ProducerInvalid("unfiltered_conflict_or_incomplete")
        fee=2+sum(3+len(d.path)+len(d.sources)+len(d.fit_versions)+int(d.guard is not None)
                    for d in selected.declarations)+len(selected.dependency_roles)
        # Reserve final exact current check including digest output work.
        final_fee=10+fee
        if final_fee>total_work_units-bw:return finish("deferred","final_current_pin_reserve")
        remaining=total_work_units-bw-final_fee
        producer_meter=ProducerMeter(remaining);producer_meter.charge(fee)
        admitted=selected.materialize(binding)
        if pm=="auto":
            common=None;eligible=True
            for law in admitted:
                producer_meter.charge(1+len(law.sources));s=frozenset(law.sources)
                if common is None:common=s
                elif common!=s:eligible=False
            pm="fixed_fit_masks" if eligible and not pairwise_distinct_leaves else "shared_masks"
        idx=_Index(local.view,admitted,caller_exclusions,independence_budget,producer_meter)
        if pm in ("fixed_fit_masks","fixed_scalar"):
            cs,uv,nodes,producer_stats=fixed_support(idx,local,pm,pairwise_distinct_leaves)
        else:
            cs,uv,nodes,producer_stats=_support(idx,local,pm,pairwise_distinct_leaves)
        pw=producer_meter.work

        # No producer antichain, chosen mask, digest or source witness is an
        # input to independent finite table computation.
        table_meter=TableMeter(remaining-pw)
        closed=_ClosedSlots(local.view,admitted,independence_budget,table_meter,caller_exclusions)
        expected,uv2,tm,table_stats=_compute(closed,local,admitted,tm,pairwise_distinct_leaves)
        table_meter.charge(len(cs)+len(expected)+len(uv))
        supplied=[]
        for c in cs:
            if type(c) is not SourceCandidate:raise TableInvalid("malformed_source_candidate")
            supplied.append((c.object,c.head_group,c.head_edge_id,c.status))
        if tuple(supplied)!=expected or uv!=uv2:
            tw=table_meter.work
            return finish("refused","independent_closed_exclusion_table_mismatch")
        tw=table_meter.work

        # The producer's positive DAG is independently replayed exactly once
        # before any result is emitted (unlike two externally separate calls).
        check=verify_source_witnesses(local.view,admitted,local,cs,nodes,caller_exclusions,
                    pairwise_distinct_leaves,independence_budget,remaining-pw-tw)
        vw=check.work_units;checked=check.witnesses_checked
        if not check.ok:return finish("deferred","source_witness:"+check.reason)

        # Charge reserved final current source/catalog exact pin check. No
        # serialized result can reach this point or replace the local base.
        fw=final_fee
        if (type(binding) is not HKBReadBinding or not _binding_current(binding)
                or binding.source_sha256!=PINNED_CORE_SHA256 or type(catalog) is not LawCatalog
                or catalog._world is not world or catalog.pin!=pin
                or catalog._binding.read_fn is not binding.read_fn
                or type(world) is not binding.map_type or world.version!=pin.generation
                or world.scope_versions.get(pin.context,"")!=pin.scope_version
                or selected.pin!=pin or not selected.complete
                or local.owner!=pin.owner or local.generation!=pin.generation
                or local.context!=pin.context or local.scope_version!=pin.scope_version
                or local.query!=query or local.law_digest!=selected.law_digest
                or local.selection_digest!=selected.selection_digest):
            return finish("refused","final_current_owner_catalog_pin_mismatch")
        diagnostic=NestedSourceIndependence("diagnostic_complete","exact_conditional_source_compatibility",
                 base,cs,uv,nodes,caller_exclusions,pairwise_distinct_leaves,pm,bw,pw,vw,True,*producer_stats)
        return finish("diagnostic_complete","single_current_base_independent_source_tables_and_witness",diagnostic,True)
    except (ProducerLimit,TableLimit) as e:
        if producer_meter is not None:pw=producer_meter.work
        if table_meter is not None:tw=table_meter.work
        return finish("deferred",str(e))
    except (ProducerInvalid,TableInvalid,ValueError,TypeError,KeyError,AttributeError) as e:
        if producer_meter is not None:pw=producer_meter.work
        if table_meter is not None:tw=table_meter.work
        return finish("refused",str(e))
