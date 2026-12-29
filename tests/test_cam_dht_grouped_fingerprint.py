"""Grouped JSON exact stream; no identity memo or skipped native owner."""
from types import SimpleNamespace
import pytest
from ziwago.research.cam_dht_grouped_fingerprint import iter_grouped_owner_chunks
from ziwago.research.cam_dht_write_index import canonical_owner_bytes,owner_sha,closed_write_batch
from ziwago.research.cam_dht_batch_similarity import Query,closed_query_batch
from ziwago.organism.trainer_handoff import runtime_source_sha256
from test_cam_dht_write_index import initial,op

@pytest.mark.parametrize("limit",[64,257,8192])
def test_exact_nested_group_boundaries(limit):
    obj=SimpleNamespace(mapping={i:[(i,-0.0,1.0,True),{str(i):("България","😀",None)}] for i in range(1000)},
        integer_set=set(range(200)),nested=[{i:tuple(range(100)) for i in range(10)}],empty={},
        mixed=[1,None,"str",False,1.0],nested_keys={(1,2):[0,1]})
    expected=canonical_owner_bytes(obj);parts=list(iter_grouped_owner_chunks(obj,max_nodes=limit))
    assert b"".join(parts)==expected
    assert max(map(len,parts))<len(expected)
    assert owner_sha(obj,scheme="canonical_json_v2",implementation="streamed_grouped")==owner_sha(obj,scheme="canonical_json_v2",implementation="streamed")

@pytest.mark.parametrize("bad",[float("nan"),float("inf"),"\ud800",object(),{1,"bad"}])
def test_invalid_owner_beyond_first_chunk(bad):
    obj=SimpleNamespace(values=list(range(10000))+[bad])
    with pytest.raises((ValueError,UnicodeError)):
        owner_sha(obj,scheme="canonical_json_v2",implementation="streamed_grouped")

def test_actual_closed_write_query_and_old_pin_rejection():
    h=initial();src=runtime_source_sha256();start=owner_sha(h,scheme="canonical_json_v2",implementation="streamed")
    ops=tuple(op(i,("a","x"+str(i))) for i in range(3,8))
    def write(impl):
        return closed_write_batch(h,ops,mode="indexed",owner_sha256=start,source_sha256=src,disposable=True,
                                     fingerprint_scheme="canonical_json_v2",fingerprint_implementation=impl)
    a,r=write("streamed");b,s=write("streamed_grouped")
    assert a.__dict__==b.__dict__ and r["final_sha256"]==s["final_sha256"]
    q=tuple(Query(tuple(c),.25,3) for c in b.episode_slot_codes.values())
    for m in ("native","csr_mixed_both"):
        x,_=closed_query_batch(a,q,mode=m,owner_sha256=r["final_sha256"],source_sha256=src,disposable=True)
        y,z=closed_query_batch(b,q,mode=m,owner_sha256=r["final_sha256"],source_sha256=src,disposable=True,fingerprint_implementation="streamed_grouped")
        assert x==y and z["fingerprint_implementation"]=="streamed_grouped"
    with pytest.raises(ValueError,match="pin mismatch"):
        closed_query_batch(b,q,mode="native",owner_sha256=start,source_sha256=src,disposable=True,fingerprint_implementation="streamed_grouped")
    with pytest.raises(ValueError):owner_sha(h,implementation="streamed_grouped")


def test_archived_grouped_fingerprint_exact_closure_evidence():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_dht_grouped_fingerprint_audit import audit
    root=Path(__file__).resolve().parents[1]/"docs/archive"
    buf=gzip.decompress((root/"cam_phase138_dht_grouped_fingerprint_2026-12-29.json.gz").read_bytes())
    raw=json.loads(buf)
    saved=json.loads((root/"cam_phase138_dht_grouped_fingerprint_audit_2026-12-29.json").read_text())
    assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
    assert audit(raw)==saved["rows"]
    assert len(saved["rows"])==7 and sum(r["mutation"] is not None for r in saved["rows"])==4
