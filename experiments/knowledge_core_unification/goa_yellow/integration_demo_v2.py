"""Public detached integration smoke for the evolving GOA cognitive menu.

Uses independently loaded exact HKB code and synthetic observations. No
runtime activation, global geometry, persisted derived facts or source
authority. Run from repository root with GOA_HKB_CORE_PATH.
"""
import json
import os
from .benchmark_pipeline import load_actual
from .integration_demo import run as baseline_demo
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin,issue_law_catalog
from .fact_dispatch import FactOnlyQuery
from .nested_source_batch import SourceExclusionRequest
from .proofs import Query
from .extraction import GraphRequest
from .cognitive_menu import (dispatch,NestedIntent,NestedSourceIntent,SourceBatchIntent,
    ObservationIntent,RecursiveIntent,CardinalityIntent,SourceDiverseIntent,
    PropositionDiverseIntent,MaximalTopologyIntent,GraphIntent)

def run(h):
    rows=baseline_demo(h)['rows']
    binding=bind_hkb_read(h.read);owner='integration_demo_v2';scope='C'
    def add(label,w,intent,expect,options=None,budget=100000):
        pin=w.version;result=dispatch(w,intent,budget=budget,hkb_binding=binding,**(options or {}))
        assert result.status==expect,(label,result.status,result.reason)
        assert not result.execution_permitted and w.version==pin and result.charged<=result.effective_budget
        rows.append(dict(case=label,status=result.status,reason=result.reason,work=result.charged,
                         scope=result.cost_scope,execution_permitted=False))
        return result
    def catalog(w,laws):
        pin,fee=caller_catalog_pin(binding,w,laws,owner=owner,context=scope)
        issue=issue_law_catalog(binding,w,laws,pin);assert issue.catalog is not None
        return pin,issue.catalog,fee+issue.work_units

    # Nested conditional proof with independent actual head group.
    w=h.Map({x:'T' for x in ('a','b','c')},tuple(h.Role(r,'T','T') for r in ('x','y','mid','head')),
          (h.Fact('x','C','a','x','b','premise1'),h.Fact('y','C','b','y','c','premise2'),
           h.Fact('head','C','a','head','c','head_group')))
    laws=(h.Law('inner',('x','y'),'mid'),h.Law('outer',('mid',),'head'))
    pin,cat,fee=catalog(w,laws);q=Query('a','head')
    n=add('nested_semantic_closure',w,NestedIntent(pin,cat,laws,q,True,'semantic_trie'),'fact')
    assert n.result.semantic_verification.ok and not n.result.replay_verified
    o=add('explicit_observed_slot',w,ObservationIntent(pin,cat,FactOnlyQuery('a','head','observed_fact_only')),'observed_slot_observed')
    assert o.result.competing_law_keys==('outer',) and not o.result.logical_conclusion_qualified
    s=add('fused_source_diagnostic',w,NestedSourceIntent(pin,cat,laws,q,operator='auto',qualification='fused_once'),'conditional_source_diagnostic')
    assert s.result.verification.strict_base_reads==1 and not s.result.hkb_support_qualified
    b=add('source_exclusion_batch',w,SourceBatchIntent(pin,cat,laws,q,(
         SourceExclusionRequest('baseline',()),SourceExclusionRequest('exclude_premise',('premise1',)))),'complete')
    assert b.result.complete_requests==2 and b.result.strict_base_reads==1 and not b.result.hkb_support_qualified
    assert b.result.outcomes[0].diagnostic.candidates[0].status=='independent_conditional'
    assert b.result.outcomes[1].diagnostic.candidates[0].status=='no_independent_derivation'

    # Legal mutually recursive observed graph. Different grammars have explicit
    # specialized modes; both use exact current catalog and independent proof.
    rw=h.Map({x:'T' for x in ('a','b','c')},tuple(h.Role(r,'T','T',False) for r in ('edge','step','reach')),
           (h.Fact('ab','C','a','edge','b','source1'),h.Fact('bc','C','b','edge','c','source2')))
    for direction,mode in (('left','regular_left_global'),('right','regular_right')):
        path=('reach','edge') if direction=='left' else ('edge','reach')
        rl=(h.Law('seed',('edge',),'reach'),h.Law('fold',('step',),'reach'),h.Law('advance',path,'step'))
        rp,rqfee=caller_catalog_pin(binding,rw,rl,owner=owner,context=scope)
        r=add('recursive_'+direction,rw,RecursiveIntent(rp,rl,Query('a','reach'),mode),'conditional_derived')
        assert r.result.complete and {v.object for v in r.result.result.values}=={'b','c'}
        auto=add('recursive_portfolio_'+direction,rw,RecursiveIntent(rp,rl,Query('a','reach'),'static_portfolio'),'conditional_derived')
        assert auto.result.complete and not auto.result.admission.semantic_result
        tiny=dispatch(rw,RecursiveIntent(rp,rl,Query('a','reach'),mode),budget=0,hkb_binding=binding)
        assert not tiny.execution_permitted
    req=GraphRequest(owner,rw.version,'C',('edge',),subjects=('a','b'),expected_scope_version=rw.scope_versions['C'])
    x=add('cardinality_graph_absent',rw,CardinalityIntent(req),'compatibility_cardinality_witness')
    assert x.independently_certified and x.pair_evidence is None
    d=add('distinct_source_objective',rw,SourceDiverseIntent(req,(('source1',3),('source2',2))),'source_diverse_compatibility_witness')
    p=add('distinct_prop_objective',rw,PropositionDiverseIntent(req,((('a','edge','b'),3),(('b','edge','c'),2))),'proposition_diverse_compatibility_witness')
    for s in (d,p):assert s.independently_certified and not s.execution_permitted
    m=add('maximal_graph_absent',rw,MaximalTopologyIntent(req),'maximal_topology_complete')
    assert m.result.complete and m.independently_certified
    z=add('final_audited_interval',rw,GraphIntent(req,'compatibility_interval','hybrid_three'),'compatibility_interval',{'build_mode':'selected'})
    assert z.result.final.final_verified
    return dict(authority='exact_pinned_HKB_Map_synthetic_fixtures',hkb_writes=0,GOA_physical_ticks=0,
                catalog_issue_work_example=fee,rows=rows)

if __name__=='__main__':print(json.dumps(run(load_actual(os.environ['GOA_HKB_CORE_PATH'])),indent=2))
