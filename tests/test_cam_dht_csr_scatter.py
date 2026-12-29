"""Equivalent first-occurrence scatter and smaller ordered edge scratch."""
import random
import pytest
from ziwago.research.cam_dht_csr_ppr import compile_rows,propagate,scalar_reference,exact_witness
from ziwago.research.cam_dht_batch_similarity import closed_query_batch
from ziwago.research.cam_dht_write_index import owner_sha
from ziwago.organism.trainer_handoff import runtime_source_sha256
from test_cam_dht_batch_similarity import fixture

@pytest.mark.parametrize("seed",range(16,32))
def test_exact_first_scatter_raw_order(seed):
    rng=random.Random(seed);nodes=tuple(range(48));rows={}
    for i in nodes:
        ids=sorted(rng.sample(nodes,rng.randrange(18)))
        vals=[rng.random()**9 for _ in ids];total=sum(vals)
        rows[i]=[(j,v/total) for j,v in zip(ids,vals)] if total else []
    g=compile_rows(nodes,lambda j:rows[j]);p0={11:.3,0:.2,42:.499999,3:1e-6}
    for prune in (False,True):
        for alpha in (.05,.85,.95):
            for iters in (1,3,8):
                a=propagate(g,p0,alpha,iters,prune=prune,strategy="first_scatter")
                b=propagate(g,p0,alpha,iters,prune=prune,strategy="first_sort")
                c=scalar_reference(g,p0,alpha,iters,prune=prune)
                assert exact_witness(a,b) and exact_witness(a,c)

def test_actual_native_both_raw_witnesses_match():
    h,queries=fixture();q=queries[0];h.store_composite_episode(q.slots,.75,.25,["a","b","c"])
    start=owner_sha(h,scheme="canonical_json_v2",implementation="streamed");src=runtime_source_sha256()
    a,r=closed_query_batch(h,queries*4,mode="csr_verify",owner_sha256=start,source_sha256=src,disposable=True)
    b,s=closed_query_batch(h,queries*4,mode="csr_scatter_verify",owner_sha256=start,source_sha256=src,disposable=True)
    assert a==b and r["csr_witnesses"]==s["csr_witnesses"] and s["csr_exact_checks"]>0
    assert owner_sha(h,scheme="canonical_json_v2",implementation="streamed")==start


def test_archived_first_scatter_raw_witnesses():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_dht_csr_scatter_audit import audit
    root=Path(__file__).resolve().parents[1]/"docs/archive"
    buf=gzip.decompress((root/"cam_phase132_dht_csr_scatter_2026-12-29.json.gz").read_bytes())
    raw=json.loads(buf)
    saved=json.loads((root/"cam_phase132_dht_csr_scatter_audit_2026-12-29.json").read_text())
    assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
    assert audit(raw)==saved["rows"]
    assert len(saved["rows"])==7 and sum(r["raw_exact_checks"] for r in saved["rows"])==1408
