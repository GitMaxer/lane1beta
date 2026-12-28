import gzip,hashlib,json
from pathlib import Path
import pytest
from tools.probes.cam_empty_scope_prune_audit import audit,audit_scale
from ziwago.research.cam_native_retry_controller import NativeRetryPolicy
from ziwago.research.cam_eligible_bucket import prune_empty_bucket_scan_if_scoped

def test_empty_scope_prune_explicit_default_and_type():
    assert not NativeRetryPolicy().prune_empty_scope
    assert NativeRetryPolicy(prune_empty_scope=True).prune_empty_scope
    with pytest.raises(ValueError):NativeRetryPolicy(prune_empty_scope=1)
    assert prune_empty_bucket_scan_if_scoped(object(),frozenset()) is False

def test_actual_native_empty_scope_archives():
    base=Path(__file__).resolve().parents[1]/"docs/archive"
    cohorts={}
    for kind,fn in (("native",audit),("scale",audit_scale)):
        buf=gzip.decompress((base/f"cam_phase111_empty_scope_{kind}_2026-12-28.json.gz").read_bytes())
        raw=json.loads(buf);saved=json.loads((base/f"cam_phase111_empty_scope_{kind}_audit_2026-12-28.json").read_text())
        assert not raw["G3_tested"] and not raw["release_permitted"]
        assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
        result=json.loads(json.dumps(fn(raw)));cohorts[kind]=result
        for a,b in zip(result,saved["rows"],strict=True):
            assert a["seed"]==b["seed"]
            if kind=="scale":assert a==b
            else:
                for k in ("known_inspected","empty_inspected","direct_calls","timing"):assert a[k]==b[k]
                for mode in ("reference","pruned"):
                    assert a["arms"][mode]["arms"]==b["arms"][mode]["arms"]
                    assert a["arms"][mode]["certificate"]["status"]==b["arms"][mode]["certificate"]["status"]
    assert sum(r["empty_inspected"][0] for r in cohorts["native"])==40113
    assert sum(r["empty_inspected"][1] for r in cohorts["native"])==0
    assert sum(r["known_inspected"][0] for r in cohorts["native"])==4091
    assert sum(r["direct_calls"] for r in cohorts["native"])==670
    assert sum(x["inspected"][0] for r in cohorts["scale"] for x in r["records"] if x["empty"])==26994
    assert sum(x["inspected"][1] for r in cohorts["scale"] for x in r["records"] if x["empty"])==0
    assert sum(x["n"] for r in cohorts["scale"] for x in r["records"])==256
