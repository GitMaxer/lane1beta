"""N15 live prospective policy comparison; no actual counterfactual commit."""
import tempfile
import pytest
from experiments.knowledge_core_unification.goa_orange_native_authority_gap.witness import setup_external
from experiments.knowledge_core_unification.goa_orange_native_positive import positive as n4
from experiments.knowledge_core_unification.nkb2_coordinate.receiver import carrier
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,Layout
from .policy import compare_source_admission
from .witness import run_pair


def test_prospective_event_filter_preserves_rank_and_refuses_no_source_fallback():
    with tempfile.TemporaryDirectory()as d:r=run_pair(28461,14111,n4._root(d))
    a=r['empty']['policy'];assert a['status']=='counterfactual_same_as_stock'and a['source_consistent_eligible']==a['eligible_events']
    p=r['new_distinct_overlap']['policy'];assert p['status']=='counterfactual_different_before_commit_only'
    assert p['stock_lane_record']=='input-0'and p['counterfactual_lane_record']=='source'and p['counterfactual_event']==p['observed_source_event_keys'][0]
    assert r['new_distinct_overlap']['actual_stock_page_event']==p['stock_event']!=p['counterfactual_event']
    q=r['foreign_same_h_budget1']['policy'];assert q['status']=='refused_no_source_consistent_eligible_event'and q['eligible_events']>0 and q['source_consistent_eligible']==0 and q['counterfactual_event']is None
    assert r['mixed_role_read']['policy']['status']=='refused_no_exported_event_authority'
    for key in ('empty','new_distinct_overlap','foreign_same_h_budget2','foreign_same_h_budget1','mixed_role_read'):
        x=r[key];assert x['policy_ticks']==0 and not x['policy']['actual_admission_performed']and not x['policy']['execution_permitted']and not x['policy']['joined_authority']and not x['policy']['semantic_witness']


def test_wrong_current_packet_rejected_in_actual_observe_session_before_commit():
    _,m,_,_,_,qa,qb=setup_external(28461);h,_=carrier(m,qa.address,Layout())
    with tempfile.TemporaryDirectory()as d:
        owner=n4.setup(14119,n4._root(d));bank=NativeKnowledgeCore(2,h.layout,capacity=2)
        try:
            wave,_,key=next(n4.schedule(14119));mapping=n4.mapping_for(14119)
            with n4.n2.observed_physics(owner)as (_,raw):
                with owner.native_knowledge_session(bank,h,mode='observe',budget=2)as s:n4.baseline._train_lesson(owner,None,'stock',key,mapping,wave,'A')
            good=compare_source_admission(s,raw,m,qa);assert good.status=='counterfactual_same_as_stock'
            with pytest.raises(ValueError):compare_source_admission(s,raw,m,qb)
            with pytest.raises(ValueError):compare_source_admission(good,raw,m,qa)
            assert not bank.pages and bank.fingerprint()==s.core_before
        finally:owner.close()
