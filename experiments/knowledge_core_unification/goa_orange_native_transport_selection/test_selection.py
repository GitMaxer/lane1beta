"""True native acquisition followed only by no-dose candidate selection."""
import tempfile
from experiments.knowledge_core_unification.goa_orange_native_positive import positive as n4
from .witness import run_pair


def test_exact_live_transport_candidate_but_foreign_same_geometry_refused():
    with tempfile.TemporaryDirectory()as d:r=run_pair(28461,13911,0,n4._root(d))
    s=r['source_read'];assert s['status']=='input_transport_candidate_only'
    assert not s['semantic_witness']and not s['joined_authority']and not s['execution_permitted']
    assert r['native_lease_valid_after_external_revocation']and r['foreign_stock_geometry_candidate']
    assert len(r['refusals'])==11 and r['exact_checkpoint_parity']and r['selection_physical_ticks']==0
    assert r['stock_page_match']and all(r['threshold_sets'])


def test_actual_two_page_stock_growth_invalidates_one_shot_transport_scope():
    with tempfile.TemporaryDirectory()as d:r=run_pair(28461,13917,0,n4._root(d),grow=True)
    g=r['growth'];assert g['status']=='acquired'and g['pages']==2 and g['source_carrier_exact']
    assert g['old_independent_role_lease_current']and g['new_independent_role_lease_current']and g['native_mixed_lease_valid']
    assert g['both_stock_select_exact_page']
    assert r['refusals']['old_observation_after_native_growth']and r['refusals']['new_packet_without_current_own_receipt']and r['refusals']['mixed_inventory_without_two_current_receipts']
    assert g['event_delivery']['dose']==0 and g['event_frame']['tick']==g['event']['tick']
