"""Versioned canonical data-only DHT fingerprint and exact old logical witness."""
import copy,json,math,struct
import pytest
from types import SimpleNamespace
from ziwago.research.cam_dht_write_index import owner_sha,canonical_owner_bytes,_freeze,closed_write_batch
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from test_cam_dht_write_index import initial,op


def tuples(x):
    return tuple(tuples(v) for v in x) if type(x) is list else x


def test_canonical_roundtrip_all_container_types_and_float_bits():
    h=SimpleNamespace(mapping={1:[1,1.0,True,None,-0.0,0.0,5e-324,1.7976931348623157e308],
        "1":("x","България","😀"),"set":{3,1}})
    raw=canonical_owner_bytes(h)
    restored=tuples(json.loads(raw))
    assert data_sha256(restored)==owner_sha(h)==data_sha256(_freeze(vars(h)))
    assert owner_sha(copy.deepcopy(h),scheme="canonical_json_v2")==owner_sha(h,scheme="canonical_json_v2")
    assert owner_sha(h,scheme="canonical_json_v2")!=owner_sha(h)


@pytest.mark.parametrize("a,b",[(1,1.),(True,1),(-0.,0.),([1],(1,)),({1:"x"},{"1":"x"}),({"a":1,"b":2},{"b":2,"a":1})])
def test_distinct_exact_owners_remain_distinct(a,b):
    x,y=SimpleNamespace(value=a),SimpleNamespace(value=b)
    assert owner_sha(x)!=owner_sha(y)
    assert owner_sha(x,scheme="canonical_json_v2")!=owner_sha(y,scheme="canonical_json_v2")


@pytest.mark.parametrize("value",[float("nan"),float("inf"),"\ud800"])
def test_new_scheme_rejects_noncanonical_scalar(value):
    with pytest.raises((ValueError,UnicodeError)):
        owner_sha(SimpleNamespace(value=value),scheme="canonical_json_v2")


def test_closed_batch_scheme_is_explicit_and_native_state_exact():
    h=initial();src=runtime_source_sha256();old=owner_sha(h);new=owner_sha(h,scheme="canonical_json_v2")
    ops=tuple(op(i,("a","b")) for i in range(3,8))
    a,r=closed_write_batch(h,ops,mode="indexed",owner_sha256=old,source_sha256=src,disposable=True)
    b,s=closed_write_batch(h,ops,mode="indexed",owner_sha256=new,source_sha256=src,disposable=True,fingerprint_scheme="canonical_json_v2")
    assert a.__dict__==b.__dict__ and owner_sha(a)==owner_sha(b)
    assert s["fingerprint_scheme"]=="canonical_json_v2" and r["fingerprint_scheme"]=="framed_v1"
    assert s["final_sha256"]==owner_sha(a,scheme="canonical_json_v2")
    with pytest.raises(ValueError):
        closed_write_batch(h,ops,mode="indexed",owner_sha256=old,source_sha256=src,disposable=True,fingerprint_scheme="canonical_json_v2")
    assert owner_sha(h)==old


def test_archived_native_fingerprint_accounting():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_dht_fingerprint_audit import audit
    root=Path(__file__).resolve().parents[1]/"docs/archive"
    buf=gzip.decompress((root/"cam_phase126_dht_fingerprint_2026-12-29.json.gz").read_bytes())
    raw=json.loads(buf)
    saved=json.loads((root/"cam_phase126_dht_fingerprint_audit_2026-12-29.json").read_text())
    assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
    assert audit(raw)==saved["rows"]
    assert len(saved["rows"])==6 and sum(r["load"]==9600 for r in saved["rows"])==2
