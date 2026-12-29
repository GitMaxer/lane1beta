"""Explicit mixed CSR mode and same-owner / mutation boundary parity."""
import pytest
from ziwago.research.cam_dht_batch_similarity import closed_query_batch
from ziwago.research.cam_dht_write_index import owner_sha
from ziwago.organism.trainer_handoff import runtime_source_sha256
from test_cam_dht_batch_similarity import fixture

def test_mixed_exact_episode_scatter_concept_sort_and_stale_owner():
    h,q=fixture();h.store_composite_episode(q[0].slots,.75,.25,["a","b","c"])
    sha=owner_sha(h,scheme="canonical_json_v2",implementation="streamed");src=runtime_source_sha256()
    outputs={};r={}
    for m in ("native","compiled_both","csr_verify","csr_scatter_verify","csr_mixed_verify","csr_mixed_both"):
        outputs[m],r[m]=closed_query_batch(h,q*4,mode=m,owner_sha256=sha,source_sha256=src,disposable=True)
    assert all(v==outputs["native"] for v in outputs.values())
    assert r["csr_verify"]["csr_witnesses"]==r["csr_scatter_verify"]["csr_witnesses"]==r["csr_mixed_verify"]["csr_witnesses"]
    assert r["csr_mixed_verify"]["csr_episode_calls"]>0 and r["csr_mixed_verify"]["csr_concept_calls"]>0
    assert r["csr_mixed_both"]["csr_strategy_by_kind"]=={"episode":"first_scatter","concept":"first_sort"}
    assert r["csr_mixed_both"]["csr_exact_checks"]==0 and not r["csr_mixed_both"]["csr_witnesses"]
    h.store_composite_episode(q[1].slots,.7,.25,["new"])
    with pytest.raises(ValueError,match="pin mismatch"):
        closed_query_batch(h,q,mode="csr_mixed_both",owner_sha256=sha,source_sha256=src,disposable=True)
    new=owner_sha(h,scheme="canonical_json_v2",implementation="streamed")
    assert new!=sha
    a,_=closed_query_batch(h,q,mode="native",owner_sha256=new,source_sha256=src,disposable=True)
    b,_=closed_query_batch(h,q,mode="csr_mixed_both",owner_sha256=new,source_sha256=src,disposable=True)
    assert a==b


def test_archived_crossover_exact_outputs_raw_witnesses_and_mutations():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_dht_crossover_audit import audit
    root=Path(__file__).resolve().parents[1]/"docs/archive"
    buf=gzip.decompress((root/"cam_phase137_dht_crossover_2026-12-29.json.gz").read_bytes())
    raw=json.loads(buf)
    saved=json.loads((root/"cam_phase137_dht_crossover_audit_2026-12-29.json").read_text())
    assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
    assert audit(raw)==saved["rows"]
    assert len(saved["rows"])==7 and sum(r["raw_exact_checks_per_strategy"] for r in saved["rows"])==448
    assert sum(len(r["mutations"]) for r in saved["rows"])==8
