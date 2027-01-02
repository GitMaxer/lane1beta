"""Bounded same-call batch of explicit source-exclusion diagnostics.

One exact current strict unfiltered caller-catalog read, same typed query and
immutable Map for the entire batch. Each explicit exclusion/pairwise request
independently rebuilds producer source masks, independent complete exclusion
tables and positive witness replay. No source result/table cache, no external
base/receipt or lease parameter, no reuse across calls or snapshots. A reserved
final exact current owner/Map/catalog/query pin check gates *all* diagnostic
outputs; stale/current conflict or pin failure cannot qualify any request.
"""
from dataclasses import dataclass,replace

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
class SourceExclusionRequest:
    request_id:str
    caller_exclusions:tuple[str,...]
    pairwise_distinct_leaves:bool=False
    producer_mode:str="auto"
    table_mode:str="auto_projected_tables"
    max_work_units:int|None=None


@dataclass(frozen=True)
class SourceRequestOutcome:
    request:SourceExclusionRequest
    status:str
    reason:str
    diagnostic:NestedSourceIndependence|None
    producer_mode:str
    table_mode:str
    producer_work:int
    table_work:int
    witness_work:int
    positive_witnesses_checked:int
    table_relation_states:int
    table_updates:int
    table_dominated_states:int
    hkb_support_qualified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

    @property
    def work_units(self):return self.producer_work+self.table_work+self.witness_work


@dataclass(frozen=True)
class SourceBatchQualification:
    status:str
    reason:str
    base:object|None
    request_count:int
    outcomes:tuple[SourceRequestOutcome,...]
    validation_work:int
    base_work:int
    selected_law_work:int
    final_work:int
    strict_base_reads:int
    final_current_pin_verified:bool=False
    hkb_support_qualified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

    @property
    def work_units(self):
        return self.validation_work+self.base_work+self.selected_law_work+self.final_work+sum(x.work_units for x in self.outcomes)

    @property
    def complete_requests(self):
        return sum(x.diagnostic is not None for x in self.outcomes) if self.final_current_pin_verified else 0


_PRODUCER_MODES=("auto","shared_masks","scalar","fixed_fit_masks","fixed_scalar")
_TABLE_MODES=("auto_tables","auto_projected_tables","general_tables","scalar_tables",
              "fixed_tables","fixed_scalar_tables","projected_tables","projected_scalar_tables")


def qualify_nested_source_batch(world,query,requests,*,binding,catalog,pin,laws,total_work_units,
        catalog_budget=CatalogBudget(),nested_budget=NestedBudget(),
        verification_budget=ExtractionBudget(max_work_units=100000,max_seeds=1,max_roles=128,
                max_role_checks=4096,max_lookups=4096,max_rows=4096,max_edges=4096,max_nodes=2048),
        independence_budget=IndependenceBudget(),max_requests=32,max_batch_witness_nodes=32768,
        max_batch_candidates=8192,shared_prefix=True):
    """Same-call bounded batch; only source request exclusions/modes vary.

    Optional request.max_work_units bounds that request's additional work;
    shared strict base/materialization/final pin work is charged once against
    the batch total. No source request is cached, including identical source
    settings under different request IDs. Embedded diagnostics account only
    per-request producer/witness work (base_work=0); batch wrapper owns the
    shared cost. Public external receipt verification remains strict.
    """
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:
        raise ValueError("bounded total work required")
    if type(max_requests) is not int or not 1<=max_requests<=64:
        raise ValueError("bounded same-call request count required")
    if (type(max_batch_witness_nodes) is not int or not 0<=max_batch_witness_nodes<=65536
            or type(max_batch_candidates) is not int or not 0<=max_batch_candidates<=65536):
        raise ValueError("bounded aggregate output shapes required")
    if type(requests) is not tuple or not 1<=len(requests)<=max_requests:
        raise ValueError("explicit bounded request tuple required")
    n=len(requests);base=None;vw=bw=lw=fw=reads=0;outcomes=[]
    vm=ProducerMeter(total_work_units)
    def finish(status,reason,ok=False):
        result=SourceBatchQualification(status,reason,base,n,tuple(outcomes),vw,bw,lw,fw,reads,ok)
        if result.work_units>total_work_units:raise AssertionError("batch pooled work exceeded")
        return result
    def empty(request,status,reason):
        return SourceRequestOutcome(request,status,reason,None,request.producer_mode,
                                    request.table_mode,0,0,0,0,0,0,0)
    # Shape validation is itself counted; no unbounded external tuple scan.
    try:
        ids=set()
        for request in requests:
            vm.charge()
            if (type(request) is not SourceExclusionRequest or not _text(request.request_id)
                   or request.request_id in ids or type(request.caller_exclusions) is not tuple
                   or len(request.caller_exclusions)>independence_budget.max_groups
                   or type(request.pairwise_distinct_leaves) is not bool
                   or request.producer_mode not in _PRODUCER_MODES or request.table_mode not in _TABLE_MODES
                   or (request.max_work_units is not None and
                     (type(request.max_work_units) is not int or not 0<=request.max_work_units<=MAX_WORK))):
                raise ValueError("invalid batch source request")
            vm.charge(len(request.caller_exclusions))
            if (not all(_text(g) for g in request.caller_exclusions)
                    or len(set(request.caller_exclusions))!=len(request.caller_exclusions)):
                raise ValueError("distinct explicit caller source exclusions required")
            ids.add(request.request_id)
        vw=vm.work
    except ProducerLimit as e:
        vw=vm.work
        return finish("deferred","batch_request_validation:"+str(e))
    base=read_qualified_catalog(world,query,binding=binding,catalog=catalog,pin=pin,laws=laws,
              total_work_units=total_work_units-vw,catalog_budget=catalog_budget,nested_budget=nested_budget,
              verification_budget=verification_budget,shared_prefix=shared_prefix)
    bw=base.work_units;reads=1
    if base.status not in ("fact","conditional_derived") or not base.replay_verified:
        outcomes.extend(empty(r,"unqualified","unfiltered_base:"+base.reason) for r in requests)
        return finish("unqualified","unfiltered_base:"+base.reason)
    local=base.read.nested;selected=base.read.selection
    if local.conflicts or not local.complete:
        outcomes.extend(empty(r,"refused","unfiltered_conflict_or_incomplete") for r in requests)
        return finish("refused","unfiltered_conflict_or_incomplete")
    fee=2+sum(3+len(d.path)+len(d.sources)+len(d.fit_versions)+int(d.guard is not None)
                         for d in selected.declarations)+len(selected.dependency_roles)
    final_fee=10+fee
    if fee+final_fee>total_work_units-vw-bw:
        outcomes.extend(empty(r,"deferred","shared_law_and_final_pin_reserve") for r in requests)
        return finish("deferred","shared_law_and_final_pin_reserve")
    lw=fee
    admitted=selected.materialize(binding)
    available=total_work_units-vw-bw-lw-final_fee

    # Private local closure: there is no independently callable worker that
    # accepts a supplied base. Every request captures this call's own exact
    # strictly qualified immutable observation view and selected Laws.
    def process(request,cap):
        pm=request.producer_mode;tm=request.table_mode
        pw=tw=ww=checked=0;table_stats=[0,0,0];producer_stats=[0,0,0]
        am=ProducerMeter(cap);bm=None
        def end(status,reason,diag=None):
            outcome=SourceRequestOutcome(request,status,reason,diag,pm,tm,pw,tw,ww,
                                          checked,*table_stats)
            if outcome.work_units>cap:raise AssertionError("request cap exceeded")
            return outcome
        try:
            if pm=="auto":
                common=None;eligible=True
                for law in admitted:
                    am.charge(1+len(law.sources));s=frozenset(law.sources)
                    if common is None:common=s
                    elif common!=s:eligible=False
                pm="fixed_fit_masks" if eligible and not request.pairwise_distinct_leaves else "shared_masks"
            idx=_Index(local.view,admitted,request.caller_exclusions,independence_budget,am)
            if pm in ("fixed_fit_masks","fixed_scalar"):
                cs,uv,nodes,producer_stats=fixed_support(idx,local,pm,request.pairwise_distinct_leaves)
            else:
                cs,uv,nodes,producer_stats=_support(idx,local,pm,request.pairwise_distinct_leaves)
            pw=am.work
            # Rebuild independent source table every time, including identical
            # request constraints. No previous request's masks/result consulted.
            bm=TableMeter(cap-pw)
            closed=_ClosedSlots(local.view,admitted,independence_budget,bm,request.caller_exclusions)
            expected,uv2,tm,table_stats=_compute(closed,local,admitted,tm,request.pairwise_distinct_leaves)
            bm.charge(len(cs)+len(expected)+len(uv))
            supplied=[]
            for c in cs:
                if type(c) is not SourceCandidate:raise TableInvalid("malformed_source_candidate")
                supplied.append((c.object,c.head_group,c.head_edge_id,c.status))
            if tuple(supplied)!=expected or uv!=uv2:
                tw=bm.work
                return end("refused","independent_closed_exclusion_table_mismatch")
            tw=bm.work
            witness=verify_source_witnesses(local.view,admitted,local,cs,nodes,request.caller_exclusions,
                        request.pairwise_distinct_leaves,independence_budget,cap-pw-tw)
            ww=witness.work_units;checked=witness.witnesses_checked
            if not witness.ok:return end("deferred","source_witness:"+witness.reason)
            # Retained only inside this batch until final exact current check.
            diag=NestedSourceIndependence("diagnostic_complete","exact_conditional_source_compatibility",
                 base,cs,uv,nodes,request.caller_exclusions,request.pairwise_distinct_leaves,
                 pm,0,pw,ww,True,*producer_stats)
            return end("diagnostic_complete","same_call_independent_source_tables_and_witness",diag)
        except (ProducerLimit,TableLimit) as e:
            pw=am.work
            if bm is not None:tw=bm.work
            return end("deferred",str(e))
        except (ProducerInvalid,TableInvalid,ValueError,TypeError,KeyError,AttributeError) as e:
            pw=am.work
            if bm is not None:tw=bm.work
            return end("refused",str(e))
    inconsistent=False;output_nodes=output_candidates=0
    for request in requests:
        if inconsistent:
            outcomes.append(empty(request,"not_attempted","prior_internal_table_mismatch"))
            continue
        cap=available if request.max_work_units is None else min(available,request.max_work_units)
        if cap<=0:
            outcomes.append(empty(request,"deferred","request_or_batch_work_limit"));continue
        outcome=process(request,cap)
        if outcome.diagnostic is not None:
            nn=len(outcome.diagnostic.nodes);nc=len(outcome.diagnostic.candidates)
            if output_nodes+nn>max_batch_witness_nodes or output_candidates+nc>max_batch_candidates:
                outcome=replace(outcome,status="deferred",reason="batch_output_shape_limit",diagnostic=None)
            else:output_nodes+=nn;output_candidates+=nc
        outcomes.append(outcome);available-=outcome.work_units
        if outcome.reason=="independent_closed_exclusion_table_mismatch":inconsistent=True
    if inconsistent:
        outcomes[:]=[replace(x,status="refused",reason="batch_internal_table_mismatch",diagnostic=None)
                     if x.diagnostic is not None else x for x in outcomes]
        return finish("refused","batch_internal_table_mismatch")
    # Final same-call exact immutable world and declaration pin. All previously
    # prepared diagnostic outputs stay private until this succeeds.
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
        outcomes[:]=[replace(x,status="refused",reason="batch_final_current_pin_mismatch",diagnostic=None)
                     if x.diagnostic is not None else x for x in outcomes]
        return finish("refused","batch_final_current_pin_mismatch")
    complete=sum(x.diagnostic is not None for x in outcomes)
    return finish("complete" if complete==n else "partial" if complete else "deferred",
                  "same_call_current_source_batch",True)
