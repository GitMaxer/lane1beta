import gzip,hashlib,json
from pathlib import Path
import pytest
from tools.probes.cam_split_source_replication_audit import audit

def test_independent_fresh_split_source_replication():
    base=Path(__file__).resolve().parents[1]/"docs/archive"
    buf=gzip.decompress((base/"cam_phase112_split_source_replication_2026-12-28.json.gz").read_bytes())
    raw=json.loads(buf);saved=json.loads((base/"cam_phase112_split_source_replication_audit_2026-12-28.json").read_text())
    assert not raw["G3_tested"] and not raw["release_permitted"]
    assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
    rows=json.loads(json.dumps(audit(raw)))
    assert [r["seed"] for r in rows]==[1373,1381,1399]
    for a,b in zip(rows,saved["rows"],strict=True):
        assert a["seed"]==b["seed"]
        for mode in a["arms"]:
            assert a["arms"][mode]["certificate"]["status"]==b["arms"][mode]["certificate"]["status"]
            assert a["arms"][mode]["arms"]==b["arms"][mode]["arms"]
            assert a["carrier"][mode]["source_residual_applied"]==b["carrier"][mode]["source_residual_applied"]
            assert a["carrier"][mode]["train_feature_geometry"]["class_gap"]==pytest.approx(b["carrier"][mode]["train_feature_geometry"]["class_gap"],abs=1e-8)
    def total(mode,key):
        return sum(r["arms"][mode]["arms"]["learned_phase_aligned"][key] for r in rows)
    assert total("epistemic_simplex","known_supported_exact")==9
    assert total("epistemic_split_source","known_supported_exact")==18
    assert total("epistemic_split_source","invalid_halt")==15
    assert total("epistemic_split_source","recovered_correct")==8
    assert rows[1]["arms"]["epistemic_simplex"]["certificate"]["writes"]==0
    assert rows[1]["arms"]["epistemic_split_source"]["certificate"]["writes"]==1
