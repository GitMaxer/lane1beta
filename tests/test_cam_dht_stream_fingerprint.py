"""Byte-identical streaming v2 SHA across different chunk boundaries."""
import pytest
import copy
from types import SimpleNamespace
from ziwago.research.cam_dht_stream_fingerprint import iter_canonical_owner_chunks
from ziwago.research.cam_dht_write_index import canonical_owner_bytes,owner_sha,closed_write_batch
from ziwago.organism.trainer_handoff import runtime_source_sha256
from test_cam_dht_write_index import initial,op

@pytest.mark.parametrize("limit",[64,128,8192])
def test_exact_bytes_and_types_across_nested_chunks(limit):
    obj=SimpleNamespace(mapping={i:[(i,-0.0,1.0,True),{str(i):("България","😀",None)}] for i in range(1000)},
        integer_set=set(range(200)),nested=[{i:tuple(range(100)) for i in range(10)}],empty={})
    expected=canonical_owner_bytes(obj)
    chunks=list(iter_canonical_owner_chunks(obj,max_nodes=limit))
    assert b"".join(chunks)==expected
    assert max(map(len,chunks))<len(expected)
    assert owner_sha(obj,scheme="canonical_json_v2")==owner_sha(obj,scheme="canonical_json_v2",implementation="streamed")


@pytest.mark.parametrize("value",[float("nan"),float("inf"),"\ud800",object()])
def test_both_implementations_reject_noncanonical_values(value):
    h=SimpleNamespace(values=list(range(10000))+[value])
    for implementation in ("buffered","streamed"):
        with pytest.raises((ValueError,UnicodeError)):
            owner_sha(h,scheme="canonical_json_v2",implementation=implementation)


def test_native_closed_copy_interop_exact_pin():
    h=initial();src=runtime_source_sha256();start=owner_sha(h,scheme="canonical_json_v2")
    ops=tuple(op(i,("a","x"+str(i))) for i in range(3,8))
    a,r=closed_write_batch(h,ops,mode="indexed",owner_sha256=start,source_sha256=src,disposable=True,fingerprint_scheme="canonical_json_v2")
    b,s=closed_write_batch(h,ops,mode="indexed",owner_sha256=start,source_sha256=src,disposable=True,fingerprint_scheme="canonical_json_v2",fingerprint_implementation="streamed")
    assert a.__dict__==b.__dict__ and r["final_sha256"]==s["final_sha256"]
    assert owner_sha(h,scheme="canonical_json_v2",implementation="streamed")==start
    with pytest.raises(ValueError):
        owner_sha(h,implementation="streamed")


def test_archived_streaming_byte_identity_and_native_receipts():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_dht_stream_fingerprint_audit import audit
    root=Path(__file__).resolve().parents[1]/"docs/archive"
    buf=gzip.decompress((root/"cam_phase127_dht_stream_fingerprint_2026-12-29.json.gz").read_bytes())
    raw=json.loads(buf)
    saved=json.loads((root/"cam_phase127_dht_stream_fingerprint_audit_2026-12-29.json").read_text())
    assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
    assert audit(raw)==saved["rows"]
    assert len(saved["rows"])==6 and sum(r["load"]==9600 for r in saved["rows"])==2
