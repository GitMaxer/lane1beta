"""Actual native DHT owners + time-valid candidate selection."""
from tools.probes.cam_native_phase25 import run
from ziwago.research.cam_dht_version import dht_eligible_if_scoped,record_dht_version_if_scoped

def test_default_dht_scope_is_state_neutral():
    assert dht_eligible_if_scoped(object()) is None
    record_dht_version_if_scoped(object(),[],0)

def test_actual_native_bitemporal_prefilter_and_eviction():
    r=run(17)
    assert len(r["bindings"])==8 and len({b["stable_fact_id"] for b in r["bindings"]})==2
    assert len({b["address_id"] for b in r["bindings"]})==8
    known=[x for x in r["rows"] if x["truth"]["status"]=="known"]
    assert sum(bool(x["prefiltered"]["top_episode_ids"]) for x in known)>sum(bool(x["postfiltered"]) for x in known)
    assert all(not x["prefiltered"]["top_episode_ids"] for x in r["rows"] if x["truth"]["status"]!="known")
    assert r["eviction"]["after"]["status"]=="known_not_resident"
    assert not r["eviction"]["result"]["top_episode_ids"]
