"""Closed write indexing preserves native order, duplicate postings and owner."""
import pytest
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from ziwago.research.cam_dht_write_index import Write,owner_sha,closed_write_batch,validate_postings
from ziwago.organism.trainer_handoff import runtime_source_sha256

def op(i,concepts):
    return Write(tuple(tuple((i+s+j)%64 for j in range(16)) for s in range(4)),.5,.2,tuple(concepts))

def initial():
    h=SBCVSAShardedHippocampus(shard_capacity=3)
    for i,c in enumerate((("a","a","b"),("b","c"),("d",))):
        x=op(i,c);h.store_composite_episode(x.slots,x.salience,x.mismatch,x.concepts)
    return h


def test_exact_closed_evictions_duplicate_postings_and_ordinary_retrieval():
    h=initial();digest=owner_sha(h);src=runtime_source_sha256()
    ops=tuple(op(i,("a","x"+str(i),"a")) for i in range(3,8))
    a,r=closed_write_batch(h,ops,mode="native",owner_sha256=digest,source_sha256=src,disposable=True)
    b,s=closed_write_batch(h,ops,mode="indexed",owner_sha256=digest,source_sha256=src,disposable=True)
    assert owner_sha(h)==digest
    assert a.__dict__==b.__dict__ and r["final_sha256"]==s["final_sha256"]
    assert s["native_write_ids"]==list(range(3,8)) and s["evictions"]==r["evictions"]==5
    assert r["allocator_global_entries"]==15 and s["allocator_global_entries"]==0
    assert s["concept_keys_reviewed"]<r["concept_keys_reviewed"]
    assert validate_postings(a)==validate_postings(b)==9
    for x in ops:
        assert a.retrieve_multiprobe(x.slots)==b.retrieve_multiprobe(x.slots)
        assert a.ppr_associative_recall(query_slot_codes=x.slots)==b.ppr_associative_recall(query_slot_codes=x.slots)

@pytest.mark.parametrize("kind",["orphan","missing","stale_allocator","empty_posting","pin"])
def test_fail_closed_before_mutating_source(kind):
    h=initial();src=runtime_source_sha256()
    if kind=="orphan":h.concept_to_episodes["a"].append(99)
    elif kind=="missing":h.concept_to_episodes["a"].pop()
    elif kind=="stale_allocator":h.next_ep_id=1
    elif kind=="empty_posting":h.concept_to_episodes["empty"]=[]
    before=owner_sha(h)
    with pytest.raises(ValueError):
        closed_write_batch(h,(op(8,("a",)),),mode="indexed",owner_sha256="0"*64 if kind=="pin" else before,source_sha256=src,disposable=True)
    assert owner_sha(h)==before

def test_out_of_order_live_allocator_exact_and_capacity_reduction():
    h=initial()
    h.episodes_vsa={i:h.episodes_vsa[i] for i in (2,0,1)}
    h.shard_capacity=1
    before=owner_sha(h);src=runtime_source_sha256()
    a,r=closed_write_batch(h,(op(7,("z",)),),mode="native",owner_sha256=before,source_sha256=src,disposable=True)
    b,s=closed_write_batch(h,(op(7,("z",)),),mode="indexed",owner_sha256=before,source_sha256=src,disposable=True)
    assert a.__dict__==b.__dict__ and r["evictions"]==s["evictions"]==3
    assert s["native_write_ids"]==[3] and list(b.episodes_vsa)==[3]
    assert owner_sha(h)==before


def test_archived_native_and_scale_accounting():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_dht_write_index_audit import audit
    root=Path(__file__).resolve().parents[1]/"docs/archive"
    buf=gzip.decompress((root/"cam_phase125_dht_write_index_2026-12-29.json.gz").read_bytes())
    raw=json.loads(buf)
    saved=json.loads((root/"cam_phase125_dht_write_index_audit_2026-12-29.json").read_text())
    assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
    result=audit(raw)
    assert len(result)==9 and result==saved["rows"]
    assert sum(r["actual_acquisition_ticks"]>0 for r in result)==3
    assert sum(r["load"]==9600 for r in result)==2
