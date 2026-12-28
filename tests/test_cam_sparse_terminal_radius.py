"""Numerical bracket tests, unknown is never evidence of infeasibility."""
import gzip,hashlib,json
from pathlib import Path
import pytest
from tools.probes.cam_sparse_terminal_radius_probe import bounds,next_radius,audit

def case(r,s):
    return {"receipt":{"radius":r,"status":s}}

def test_unknown_does_not_move_proved_bound():
    a=[case(1.75,"certified_infeasible"),case(2.,"certified_feasible")]
    assert bounds(a)==(1.75,2.) and next_radius(a)==1.875
    a.append(case(1.875,"unresolved_no_candidate"))
    assert bounds(a)==(1.75,2.) and next_radius(a)==1.8125
    a.append(case(1.8125,"certified_infeasible"));assert bounds(a)==(1.8125,2.)
    a.append(case(1.9375,"certified_feasible"));assert bounds(a)==(1.8125,1.9375)

def test_contradictory_bound_fails_and_no_upper_stops():
    assert next_radius([case(1.5,"unresolved_no_candidate")]) is None
    with pytest.raises(RuntimeError):bounds([case(1.8,"certified_infeasible"),case(1.7,"certified_feasible")])

def test_real_frozen_bank_radius_archive_all_attempts():
    base=Path(__file__).resolve().parents[1]/"docs/archive"
    buf=gzip.decompress((base/"cam_phase105_sparse_required_radius_2026-12-28.json.gz").read_bytes())
    raw=json.loads(buf);saved=json.loads((base/"cam_phase105_sparse_required_radius_audit_2026-12-28.json").read_text())
    assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"] and not raw["G3_tested"] and not raw["release_permitted"]
    rows=json.loads(json.dumps(audit(raw,base)))
    assert len(rows)==5
    for r,q in zip(rows,saved["fixtures"],strict=True):
        assert r["seed"]==q["seed"] and r["lower"]==q["lower"] and r["upper"]==q["upper"] and r["attempts"]==q["attempts"]
        assert r["upper"]-r["lower"]==.00390625
        assert r["lower"]>=1.75 and r["upper"]<2. and len(r["attempts"])==8
    statuses=[s for r in rows for _,s in r["attempts"]]
    assert statuses.count("certified_feasible")==22 and statuses.count("certified_infeasible")==18
