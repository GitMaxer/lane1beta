"""Closed exact normalized adjacency reuse preserves native full recurrence."""
import pytest
from ziwago.research.cam_dht_batch_similarity import closed_query_batch
from ziwago.research.cam_dht_write_index import owner_sha
from ziwago.organism.trainer_handoff import runtime_source_sha256
from test_cam_dht_batch_similarity import fixture

@pytest.mark.parametrize("mode",["ppr_cache","compiled_both"])
def test_same_snapshot_native_ppr_cache(mode):
    h,queries=fixture()
    # Add actual concept graph through a new native store.
    q=queries[0];h.store_composite_episode(q.slots,.75,.25,["a","b","c"])
    start=owner_sha(h,scheme="canonical_json_v2",implementation="streamed");src=runtime_source_sha256()
    queries=queries*4
    a,r=closed_query_batch(h,queries,mode="native",owner_sha256=start,source_sha256=src,disposable=True)
    b,s=closed_query_batch(h,queries,mode=mode,owner_sha256=start,source_sha256=src,disposable=True)
    assert a==b
    assert r["episode_calls"]==s["episode_calls"]>0
    assert s["episode_new_rows"]<r["episode_new_rows"] and s["episode_new_rows"]==s["episode_peak_rows"]
    assert s["concept_new_rows"]<=r["concept_new_rows"]
    assert s["ppr_cache_bytes"]>0 and r["ppr_cache_bytes"]==0
    assert owner_sha(h,scheme="canonical_json_v2",implementation="streamed")==start


def test_stale_graph_pin_rejected_before_cache_scope():
    h,queries=fixture()
    start=owner_sha(h,scheme="canonical_json_v2",implementation="streamed");src=runtime_source_sha256()
    h.link_episodes(0,47,weight=.99)
    with pytest.raises(ValueError):
        closed_query_batch(h,queries,mode="ppr_cache",owner_sha256=start,source_sha256=src,disposable=True)


def test_archived_native_ppr_cache_receipts():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_dht_closed_ppr_cache_audit import audit
    root=Path(__file__).resolve().parents[1]/"docs/archive"
    buf=gzip.decompress((root/"cam_phase130_dht_closed_ppr_cache_2026-12-29.json.gz").read_bytes())
    raw=json.loads(buf)
    saved=json.loads((root/"cam_phase130_dht_closed_ppr_cache_audit_2026-12-29.json").read_text())
    assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
    assert audit(raw)==saved["rows"]
    assert len(saved["rows"])==7 and sum(r["load"]==9600 for r in saved["rows"])==2
