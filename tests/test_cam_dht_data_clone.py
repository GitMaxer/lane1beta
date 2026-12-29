"""Structural clone never shares mutable native containers."""
import copy
import pytest
from ziwago.research.cam_dht_data_clone import clone_data,clone_native_dht,mutable_identities
from ziwago.research.cam_dht_write_index import owner_sha,closed_write_batch
from ziwago.organism.trainer_handoff import runtime_source_sha256
from test_cam_dht_write_index import initial,op


def test_recursive_tuple_and_mutable_alias_isolation():
    immutable=(1,(2,3))
    shared=[immutable]
    value={"a":shared,"b":(shared,immutable),"s":{1,2}}
    result=clone_data(value,{},set())
    assert result==value
    assert result["a"] is result["b"][0] and result["a"] is not shared
    assert result["b"][1] is immutable and result["a"][0] is immutable
    assert not (mutable_identities(value)&mutable_identities(result))
    result["a"].append(4);result["s"].add(3)
    assert shared==[immutable] and value["s"]=={1,2}


def test_reject_cycle_and_unknown_object():
    a=[];a.append(a)
    for value in (a,object(),{1:"a",2:object()}):
        with pytest.raises(ValueError):clone_data(value,{},set())


def test_complete_native_state_and_alias_isolation():
    h=initial();before=owner_sha(h)
    a=clone_native_dht(h);b=copy.deepcopy(h)
    assert a.__dict__==b.__dict__ and owner_sha(a)==owner_sha(b)==before
    assert not (mutable_identities(vars(h))&mutable_identities(vars(a)))
    a.concept_to_episodes["a"].append(99);a.shard_buckets[0].clear()
    assert owner_sha(h)==before


def test_closed_copy_choice_exact_native_outputs():
    h=initial();src=runtime_source_sha256();start=owner_sha(h,scheme="canonical_json_v2")
    ops=tuple(op(i,("a","b")) for i in range(3,8))
    kw=dict(mode="indexed",owner_sha256=start,source_sha256=src,disposable=True,
        fingerprint_scheme="canonical_json_v2",fingerprint_implementation="streamed")
    a,r=closed_write_batch(h,ops,copy_implementation="deepcopy",**kw)
    b,s=closed_write_batch(h,ops,copy_implementation="data_only",**kw)
    assert a.__dict__==b.__dict__ and r["final_sha256"]==s["final_sha256"]
    assert s["copy_implementation"]=="data_only" and s["copy_ms"]>=0.
    assert not (mutable_identities(vars(h))&mutable_identities(vars(b)))
    assert owner_sha(h,scheme="canonical_json_v2")==start


def test_archived_data_clone_receipts():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_dht_data_clone_audit import audit
    root=Path(__file__).resolve().parents[1]/"docs/archive"
    buf=gzip.decompress((root/"cam_phase128_dht_data_clone_2026-12-29.json.gz").read_bytes())
    raw=json.loads(buf)
    saved=json.loads((root/"cam_phase128_dht_data_clone_audit_2026-12-29.json").read_text())
    assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
    assert audit(raw)==saved["rows"]
    assert len(saved["rows"])==6 and sum(r["load"]==9600 for r in saved["rows"])==2
