"""Physical regression and negative guards; no semantic qualification."""
from dataclasses import replace
import tempfile
import pytest
from experiments.knowledge_core_unification.goa_orange_native_authority_gap.witness import setup_external
from experiments.knowledge_core_unification.goa_orange_native_positive import positive as n4
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,Layout
from .receipt import TransportCoordinator
from .witness import run_pair


def test_exact_live_transport_and_all_stale_or_foreign_receipts_refused():
    with tempfile.TemporaryDirectory()as d:r=run_pair(28461,13811,n4._root(d))
    assert r['status']=='input_transport_observed'and len(r['refusals'])==11
    assert r['independently_valid_native_after_external_revoke']and r['native_bank_unchanged_after_acquisition']
    x=r['receipt'];assert not x['execution_permitted']and not x['joined_authority']and not x['semantic_witness']
    assert x['delivery_base_sha']==x['delivery_afferent_sha']and x['delivery_dose']==0 and x['zero_dose_rows']>0
    assert x['event_spikes']>0 and x['mesh_tags']>0 and x['event_tick']>0
    assert len({a['event']for a in x['native_roles']})==1 and x['native_roles'][0]['event']==x['event_key']


def test_proof_mutation_during_stock_lesson_does_not_create_page():
    with tempfile.TemporaryDirectory()as d:r=run_pair(28461,13817,n4._root(d),mutate_during_lesson=True)
    assert r['status']=='mid_request_stale_refused'and r['physical_ticks']>0 and r['no_acquired_page']


def test_altered_external_packet_rejected_before_stock_lesson():
    _,m,_,_,_,q,_=setup_external(28461)
    with tempfile.TemporaryDirectory()as d:
        owner=n4.setup(13819,n4._root(d));bank=NativeKnowledgeCore(2,Layout(),capacity=2);v=CoordinateView(owner,bank)
        try:
            c=TransportCoordinator(m,owner,bank,v);tick=int(owner.chemistry.tick);pin=bank.fingerprint()
            with pytest.raises(ValueError):c.acquire(replace(q,pins=q.pins[:1]),'bad',lambda:pytest.fail('must refuse before lesson'))
            assert int(owner.chemistry.tick)==tick and not bank.pages and bank.fingerprint()==pin
        finally:owner.close()
