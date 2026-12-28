"""Actual native DHT graph temporal edge admission."""
from tools.probes.cam_native_phase27 import run
from ziwago.research.cam_dht_chronology import dht_temporal_predecessor_if_scoped

def test_default_dht_temporal_hook_unchanged():
    assert dht_temporal_predecessor_if_scoped(object(),3,2)==2

def test_native_interleaved_store_temporal_edges_and_eviction():
    r=run(17,"interleaved")["arms"]
    assert sum(x["selected_temporal_predecessor"] is not None for x in r["legacy_observe"]["dht_receipts"])==7
    assert sum(x["selected_proven"] for x in r["legacy_observe"]["dht_receipts"])==0
    assert sum(x["selected_proven"] for x in r["provenance_only"]["dht_receipts"])==6
    assert r["default"]["dht_bank_sha256"]==r["provenance_only"]["dht_bank_sha256"]
    assert r["default"]["resident_graph"]!=r["provenance_only"]["resident_graph"]
    ev=run(17,"interleaved",capacity=1)["arms"]["provenance_only"]
    assert len(ev["resident_ids"])==1
    assert all(x["selected_temporal_predecessor"] is None for x in ev["dht_receipts"])
