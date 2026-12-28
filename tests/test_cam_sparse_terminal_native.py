"""Re-audit real native W-only transfer; no invented physical events."""
import gzip,hashlib,json
from pathlib import Path
import pytest
from tools.probes.cam_sparse_terminal_native_audit import audit

def test_real_sparse_owner_transfer_archives():
    base=Path(__file__).resolve().parents[1]/"docs/archive"
    cohorts={}
    for cohort in ("repeat","fresh"):
        buf=gzip.decompress((base/f"cam_phase104_sparse_terminal_native_{cohort}_2026-12-28.json.gz").read_bytes())
        raw=json.loads(buf);saved=json.loads((base/f"cam_phase104_sparse_terminal_native_{cohort}_audit_2026-12-28.json").read_text())
        assert not raw["G3_tested"] and not raw["release_permitted"]
        assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
        rows=json.loads(json.dumps(audit(raw)));cohorts[cohort]=rows
        for r,q in zip(rows,saved["rows"],strict=True):
            for name in ("seed","fit_rollouts","fit_ticks","fit_frames"):assert r[name]==q[name]
            for arm in ("dense","sparse"):
                a,b=r["arms"][arm],q["arms"][arm]
                assert a["arms"]==b["arms"] and a["matched_eligible"]==b["matched_eligible"]
                assert a["certificate"]["writes"]==b["certificate"]["writes"]==1
                assert a["certificate"]["upper"]==pytest.approx(b["certificate"]["upper"],abs=1e-8)
    def total(bank,key,co=("repeat","fresh")):
        return sum(r["arms"][bank]["arms"]["learned_phase_aligned"][key] for s in co for r in cohorts[s])
    assert total("dense","known_supported_exact")==17 and total("sparse","known_supported_exact")==16
    assert total("dense","known_supported_exact",("fresh",))==total("sparse","known_supported_exact",("fresh",))==8
    assert total("dense","invalid_halt")==total("sparse","invalid_halt")==24
    assert total("dense","physical_ticks")==total("sparse","physical_ticks")==744
    assert total("dense","recovered")==total("sparse","recovered")==12
