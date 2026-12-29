"""Exact scalar/range parity of actual native vector similarity batches."""
import random
import pytest
import numpy as np
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from ziwago.research.cam_dht_batch_similarity import Query,closed_query_batch,_vector_scores,MODES
from ziwago.research.cam_dht_write_index import owner_sha
from ziwago.organism.trainer_handoff import runtime_source_sha256

def test_full_vector_similarity_for_dense_and_sparse():
    rng=random.Random(191)
    for n,bl in ((16,64),(8,1),(32,65536)):
        h=SBCVSAShardedHippocampus(n_blocks=n,block_len=bl)
        q=tuple(rng.randrange(bl) for _ in range(n))
        codes=[tuple(rng.randrange(bl) for _ in range(n)) for _ in range(80)]
        codes.append(tuple((int(round(.5*(bl-1)))+3*j)%bl for j in range(n)))
        for sparse in (False,True):
            assert _vector_scores(q,np.asarray(codes,dtype=np.uint16),n,bl,sparse=sparse)==[h.block_similarity(q,c,sparse_activity=sparse) for c in codes]


def fixture():
    h=SBCVSAShardedHippocampus(shard_capacity=64,n_lsh_buckets=8)
    rng=random.Random(193)
    for i in range(48):
        codes=[tuple([0,0,0,0]+[rng.randrange(64) for _ in range(12)]) for _ in range(4)]
        h.store_composite_episode(codes,.5+i%5*.1,.25)
    # Genuine stale membership should not mask a later valid record.
    q=h.episode_slot_codes[10];h.shard_buckets[0][0].insert(0,(10,tuple([0]*16),-1.0))
    return h,tuple(Query(tuple(h.episode_slot_codes[i]),.25,3) for i in (0,10,20,47))

def test_actual_native_closed_query_batch_exact_with_stale_record():
    h,queries=fixture();start=owner_sha(h,scheme="canonical_json_v2",implementation="streamed");src=runtime_source_sha256()
    out={};receipts={}
    for mode in MODES:
        out[mode],receipts[mode]=closed_query_batch(h,queries,mode=mode,owner_sha256=start,source_sha256=src,disposable=True)
    assert out["native"]==out["query_local"]==out["compiled"]
    assert owner_sha(h,scheme="canonical_json_v2",implementation="streamed")==start
    for m in MODES[1:]:
        assert receipts[m]["vector_rows"]>0
        assert receipts[m]["candidate_rows"]==receipts[m]["vector_rows"]+receipts[m]["scalar_fallback_rows"]
    assert receipts["compiled"]["matrix_bytes"]>0 and receipts["query_local"]["matrix_bytes"]==0


def test_wrong_owner_pin_and_geometry_fail_closed():
    h,queries=fixture();start=owner_sha(h,scheme="canonical_json_v2",implementation="streamed");src=runtime_source_sha256()
    with pytest.raises(ValueError):
        closed_query_batch(h,queries,mode="compiled",owner_sha256="0"*64,source_sha256=src,disposable=True)
    with pytest.raises(ValueError):
        closed_query_batch(h,(Query((tuple(range(8)),),.25,3),),mode="compiled",owner_sha256=start,source_sha256=src,disposable=True)
    assert owner_sha(h,scheme="canonical_json_v2",implementation="streamed")==start


def test_archived_native_candidate_batch_parity():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_dht_batch_similarity_audit import audit
    root=Path(__file__).resolve().parents[1]/"docs/archive"
    buf=gzip.decompress((root/"cam_phase129_dht_batch_similarity_2026-12-29.json.gz").read_bytes())
    raw=json.loads(buf)
    saved=json.loads((root/"cam_phase129_dht_batch_similarity_audit_2026-12-29.json").read_text())
    assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
    assert audit(raw)==saved["rows"]
    assert len(saved["rows"])==7 and sum(r["load"]==9600 for r in saved["rows"])==2
