"""One strict detached acceptance contract for caller-complete nested laws.

Independent scan checks declaration closure, independent verifier checks all
current proof leaves and applications, current exact replay checks alternatives
considered by the bounded evaluator. A valid witness is not completeness;
none of these checks establish a global law registry, independent empirical
support, native source association, or permission to write or execute.
"""
from dataclasses import dataclass, replace
from .law_catalog import (CatalogBudget, CatalogPin, LawCatalog, MAX_WORK,
                          nested_from_catalog,verify_selection_scan)
from .nested_reasoning import NestedBudget, nested_reason,verify_nested_witnesses
from .extraction import ExtractionBudget
from .hkb_direct import HKBReadBinding
from .proofs import Query
from .nested_closure_verifier import verify_nested_closure


@dataclass(frozen=True)
class QualifiedCatalogRead:
    status:str
    reason:str
    read:object|None
    selection_verification:object|None
    witness_verification:object|None
    replay_verified:bool
    qualified_values:tuple
    read_work:int
    selection_work:int
    materialization_work:int
    witness_work:int
    replay_work:int
    budget:int
    execution_permitted:bool=False
    write_permitted:bool=False
    semantic_verification:object|None=None
    closure_work:int=0

    @property
    def work_units(self):
        return self.read_work+self.selection_work+self.materialization_work+self.witness_work+self.replay_work+self.closure_work


def read_qualified_catalog(world,query,*,binding,catalog,pin,laws,total_work_units,
                           catalog_budget=CatalogBudget(),nested_budget=NestedBudget(),
                           verification_budget=ExtractionBudget(max_work_units=10000,
                                max_seeds=1,max_roles=32,max_lookups=4096,max_role_checks=4096,
                                max_rows=4096,max_edges=1024,max_nodes=512),
                           shared_prefix=False,qualification='exact_replay'):
    """Warm catalog read, then stricter bounded detached qualification.

    Caller must provide the same complete authorized declaration tuple used
    to issue the process-local handle. Issuance cost is separate and must be
    included in fresh or amortized comparisons. A local positive remains
    diagnostic until selection, witness, and replay checks all pass.
    """
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:
        raise ValueError('bounded work cap required')
    if (type(binding) is not HKBReadBinding or type(catalog) is not LawCatalog
        or type(pin) is not CatalogPin or not isinstance(query,Query)
        or query.object is not None or type(laws) is not tuple
        or type(shared_prefix) is not bool or qualification not in ('exact_replay','semantic_closure','semantic_trie')):
        raise ValueError('exact issued catalog, binding and open typed query required')
    route=None; sv=None;wv=None;semantic=None;verified=False
    c=s=m=w=r=cl=0
    def finish(status,reason,values=()):
        out=QualifiedCatalogRead(status,reason,route,sv,wv,verified,values,c,s,m,w,r,total_work_units,
                                 semantic_verification=semantic,closure_work=cl)
        if out.work_units>total_work_units:raise AssertionError('catalog acceptance exceeded cap')
        return out
    def left():return total_work_units-c-s-m-w-r-cl
    route=nested_from_catalog(catalog,world,pin,query,total_work_units=total_work_units,
                              catalog_budget=catalog_budget,nested_budget=nested_budget,
                              shared_prefix=shared_prefix)
    c=route.work_units
    local=route.nested
    if local is None or local.status not in ('conditional_derived','fact') or not local.complete:
        return finish('unqualified',route.reason)
    sv=verify_selection_scan(binding,world,laws,pin,route.selection,expected_predicate=query.predicate,
                             budget=replace(catalog_budget,max_work_units=min(catalog_budget.max_work_units,left())))
    s=sv.work_units
    if not sv.ok:return finish('unqualified','selection:'+sv.reason)
    fee=2+sum(3+len(d.path)+len(d.sources)+len(d.fit_versions)+int(d.guard is not None)
              for d in route.selection.declarations)+len(route.selection.dependency_roles)
    if fee>left():return finish('unqualified','materialization_budget')
    m=fee
    selected=route.selection.materialize(binding)
    if qualification in ('semantic_closure','semantic_trie'):
        semantic=verify_nested_closure(world,local,selected,owner=pin.owner,total_budget=left(),
                                      verification_budget=verification_budget,closure_budget=nested_budget,
                                      method='trie' if qualification=='semantic_trie' else 'set_reference')
        wv=semantic.witness;w=wv.work if wv is not None else 0;cl=semantic.closure_work
        if not semantic.ok:return finish('unqualified','semantic:'+semantic.reason)
        return finish(local.status,'detached_caller_catalog_semantic_closure_verified',local.values)
    wv=verify_nested_witnesses(world,local,selected,owner=pin.owner,
             verification_budget=replace(verification_budget,max_work_units=min(verification_budget.max_work_units,left())))
    w=wv.work
    if not wv.ok:return finish('unqualified','witness:'+wv.reason)
    replay=nested_reason(world,query,selected,owner=pin.owner,context=pin.context,
                    expected_generation=pin.generation,expected_scope_version=pin.scope_version,
                    expected_law_digest=route.selection.law_digest,selection_digest=route.selection.selection_digest,
                    budget=replace(nested_budget,max_work_units=min(nested_budget.max_work_units,left())),
                    shared_prefix=shared_prefix)
    r=replay.work
    verified=(replay==local and replay.certificate==local.certificate
              and world.version==pin.generation
              and world.scope_versions.get(pin.context)==pin.scope_version)
    if not verified:return finish('unqualified','replay:'+replay.reason)
    return finish(local.status,'detached_caller_catalog_and_replay_verified',local.values)
