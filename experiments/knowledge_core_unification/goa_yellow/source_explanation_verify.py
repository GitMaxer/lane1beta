"""External current verification of decoded output-only source explanations.

A decoded wire is not a trusted base or support receipt. Strict current
caller-catalog proof is recomputed for the supplied actual Map/query, then
the full source/version/type/Law dictionary is checked against that new base.
Each successful request's complete source-exclusion table and actual positive
witnesses are independently re-evaluated. Failed/deferred original request
metadata remains unqualified. One exact final current pin check gates acceptance
of the decoded successful receipts; no hash matcher substitutes for authority.
"""
from dataclasses import dataclass

from .law_catalog import CatalogBudget,LawCatalog,MAX_WORK,LawDeclaration
from .nested_reasoning import NestedBudget
from .extraction import EdgeRef,ExtractionBudget
from .hkb_direct import HKBReadBinding,PINNED_CORE_SHA256,_binding_current
from .qualified_catalog_read import read_qualified_catalog
from .nested_source_independence import IndependenceBudget,SourceCandidate,verify_source_witnesses
from .nested_source_completeness import _ClosedSlots,_compute,_Meter,_Limit,_Invalid
from .nested_source_batch import SourceExclusionRequest,_PRODUCER_MODES,_TABLE_MODES
from .source_explanation_codec import (DecodedSourceExplanations,RequestExplanation,
                                       ExplanationBudget)


@dataclass(frozen=True)
class ExplanationCurrentVerification:
    ok:bool
    reason:str
    request_count:int
    verified_successful_requests:int
    positive_witnesses_checked:int
    base_work:int
    dictionary_work:int
    table_work:int
    witness_work:int
    final_work:int
    strict_base_reads:int
    all_requests_qualified:bool=False
    hkb_support_qualified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

    @property
    def work_units(self):
        return self.base_work+self.dictionary_work+self.table_work+self.witness_work+self.final_work


def verify_source_explanations_current(decoded,world,query,requests,*,binding,catalog,pin,laws,
        total_work_units,catalog_budget=CatalogBudget(),nested_budget=NestedBudget(),
        verification_budget=ExtractionBudget(max_work_units=100000,max_seeds=1,max_roles=128,
             max_role_checks=4096,max_lookups=4096,max_rows=4096,max_edges=4096,max_nodes=2048),
        independence_budget=IndependenceBudget(),explanation_budget=ExplanationBudget(),shared_prefix=True):
    """External actual current acceptance; no supplied prior base is used."""
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:
        raise ValueError("bounded total work required")
    if type(requests) is not tuple or not 1<=len(requests)<=explanation_budget.max_requests:
        raise ValueError("explicit expected complete request tuple required")
    n=len(requests);bw=dw=tw=ww=fw=reads=checked=qualified=0
    pre=_Meter(total_work_units);dm=None;tm=None
    def finish(ok,reason):
        result=ExplanationCurrentVerification(ok,reason,n,qualified if ok else 0,checked if ok else 0,
                                  bw,dw,tw,ww,fw,reads,ok and qualified==n)
        if result.work_units>total_work_units:raise AssertionError("explanation verification cap exceeded")
        return result
    try:
        pre.charge(2)
        if (type(decoded) is not DecodedSourceExplanations or decoded.hkb_support_qualified
                or decoded.execution_permitted or decoded.write_permitted
                or decoded.header.pin!=pin or decoded.header.query!=query
                or decoded.final_current_pin_verified is not True
                or type(decoded.requests) is not tuple or len(decoded.requests)!=n
                or type(decoded.observations) is not tuple or len(decoded.observations)>explanation_budget.max_edges
                or type(decoded.laws) is not tuple or len(decoded.laws)>explanation_budget.max_laws):
            raise _Invalid("external_explanation_header_or_shape")
        ids=set();nodes=0;candidates=0
        for req,ex in zip(requests,decoded.requests):
            pre.charge()
            if (type(req) is not SourceExclusionRequest or type(ex) is not RequestExplanation
                    or req!=ex.request or req.request_id in ids or req.producer_mode not in _PRODUCER_MODES
                    or req.table_mode not in _TABLE_MODES or ex.status not in ("diagnostic_complete","deferred","refused","unqualified","not_attempted")
                    or type(ex.nodes) is not tuple
                    or type(ex.candidates) is not tuple or type(ex.unobserved_conditional_values) is not tuple
                    or len(ex.unobserved_conditional_values)>4096):
                raise _Invalid("expected_request_inventory_mismatch")
            ids.add(req.request_id);nodes+=len(ex.nodes);candidates+=len(ex.candidates)
            if nodes>explanation_budget.max_nodes or candidates>explanation_budget.max_candidates:
                raise _Limit("external_explanation_output_limit")
            if ex.diagnostic_reason is None:
                if ex.status=="diagnostic_complete" or ex.nodes or ex.candidates or ex.unobserved_conditional_values:
                    raise _Invalid("unqualified_request_has_source_diagnostic")
            elif ex.status!="diagnostic_complete":
                raise _Invalid("external_diagnostic_status")
        dw=pre.work
    except _Limit as e:
        dw=pre.work;return finish(False,str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:
        dw=pre.work;return finish(False,str(e))
    base=read_qualified_catalog(world,query,binding=binding,catalog=catalog,pin=pin,laws=laws,
              total_work_units=total_work_units-dw,catalog_budget=catalog_budget,nested_budget=nested_budget,
              verification_budget=verification_budget,shared_prefix=shared_prefix)
    bw=base.work_units;reads=1
    if base.status not in ("fact","conditional_derived") or not base.replay_verified:
        return finish(False,"unfiltered_base:"+base.reason)
    try:
        local=base.read.nested;selected=base.read.selection
        fee=2+sum(3+len(d.path)+len(d.sources)+len(d.fit_versions)+int(d.guard is not None)
                   for d in selected.declarations)+len(selected.dependency_roles)
        final_fee=10+fee
        if final_fee>total_work_units-bw-dw:return finish(False,"final_current_pin_reserve")
        remaining=total_work_units-bw-dw-final_fee
        dm=_Meter(remaining);dm.charge(fee)
        admitted=selected.materialize(binding)
        if (decoded.header.law_digest!=local.law_digest or decoded.header.selection_digest!=local.selection_digest
                or local.owner!=pin.owner or local.generation!=pin.generation or local.context!=pin.context
                or local.scope_version!=pin.scope_version or local.query!=query):
            raise _Invalid("current_selected_catalog_header_mismatch")
        current={}
        for e in local.view.edges:dm.charge();current[e.id]=e
        edges={}
        for e in decoded.observations:
            dm.charge(11)
            if type(e) is not EdgeRef or e.id in edges or current.get(e.id)!=e:
                raise _Invalid("actual_current_source_version_receipt_mismatch")
            edges[e.id]=e
        current_laws={d.key:d for d in selected.declarations};dm.charge(len(current_laws))
        ld={}
        for d in decoded.laws:
            dm.charge()
            if type(d) is not LawDeclaration or d.key in ld:raise _Invalid("duplicate_or_malformed_wire_law")
            dm.charge(3+len(d.path)+len(d.sources)+2*len(d.fit_versions)+int(d.guard is not None))
            if current_laws.get(d.key)!=d:raise _Invalid("actual_selected_law_signature_mismatch")
            ld[d.key]=d
        used_edges=set();used_laws=set()
        # Explicitly ensure all referenced wire provenance identities match
        # exact actual dictionaries, not only the eventual proof node keys.
        for ex in decoded.requests:
            if ex.diagnostic_reason is None:continue
            for node in ex.nodes:
                dm.charge()
                if node.observed_edge_id is not None:
                    if node.observed_edge_id not in edges:raise _Invalid("wire_observation_dictionary_omission")
                    used_edges.add(node.observed_edge_id)
                if node.guard_edge_id is not None:
                    if node.guard_edge_id not in edges:raise _Invalid("wire_guard_dictionary_omission")
                    used_edges.add(node.guard_edge_id)
                if node.law_key is not None:
                    if node.law_key not in ld:raise _Invalid("wire_law_dictionary_omission")
                    used_laws.add(node.law_key)
            for c in ex.candidates:
                dm.charge()
                if type(c) is not SourceCandidate or c.head_edge_id not in edges:
                    raise _Invalid("wire_head_dictionary_omission")
                used_edges.add(c.head_edge_id)
        if len(used_edges)!=len(edges) or len(used_laws)!=len(ld):raise _Invalid("unreferenced_wire_provenance")
        meta_complete=sum(ex.diagnostic_reason is not None for ex in decoded.requests)
        expected_batch="complete" if meta_complete==n else "partial" if meta_complete else "deferred"
        if decoded.batch_status!=expected_batch:raise _Invalid("external_batch_status_mismatch")
        dw+=dm.work;remaining-=dm.work;dm=None
        for ex in decoded.requests:
            if ex.diagnostic_reason is None:continue # no negative claims from failed request
            req=ex.request
            if (type(req.caller_exclusions) is not tuple or len(req.caller_exclusions)>independence_budget.max_groups
                    or type(req.pairwise_distinct_leaves) is not bool):raise _Invalid("invalid_wire_source_constraints")
            # This independent table receives no producer node/mask inputs.
            tm=_Meter(remaining)
            slots=_ClosedSlots(local.view,admitted,independence_budget,tm,req.caller_exclusions)
            expected,uv,actual_mode,_=_compute(slots,local,admitted,req.table_mode,req.pairwise_distinct_leaves)
            tm.charge(len(ex.candidates)+len(expected)+len(ex.unobserved_conditional_values))
            supplied=tuple((c.object,c.head_group,c.head_edge_id,c.status) for c in ex.candidates)
            if supplied!=expected or uv!=ex.unobserved_conditional_values or actual_mode!=ex.table_mode:
                raise _Invalid("external_explanation_independent_source_table_mismatch")
            # Producer mode in metadata never qualifies a result; nevertheless
            # validate exact expected mode resolution to preserve explanation.
            if req.producer_mode=="auto":
                common=None;eligible=True
                for l in admitted:
                    tm.charge(1+len(l.sources));g=frozenset(l.sources)
                    if common is None:common=g
                    elif g!=common:eligible=False
                pm="fixed_fit_masks" if eligible and not req.pairwise_distinct_leaves else "shared_masks"
            else:pm=req.producer_mode
            if ex.producer_mode!=pm:raise _Invalid("external_explanation_producer_mode_mismatch")
            tw+=tm.work;remaining-=tm.work;tm=None
            v=verify_source_witnesses(local.view,admitted,local,ex.candidates,ex.nodes,
                        req.caller_exclusions,req.pairwise_distinct_leaves,independence_budget,remaining)
            ww+=v.work_units;remaining-=v.work_units
            if not v.ok:return finish(False,"external_witness:"+v.reason)
            checked+=v.witnesses_checked;qualified+=1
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
            return finish(False,"final_current_owner_catalog_pin_mismatch")
        return finish(True,"current_exact_reconstructed_explanations")
    except _Limit as e:
        if dm is not None:dw+=dm.work
        if tm is not None:tw+=tm.work
        return finish(False,str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:
        if dm is not None:dw+=dm.work
        if tm is not None:tw+=tm.work
        return finish(False,str(e))
