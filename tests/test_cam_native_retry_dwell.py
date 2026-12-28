import pytest
from ziwago.research.cam_native_retry_controller import NativeRetryPolicy,_fresh_recall_hit

def test_fresh_direct_scope_hit_not_retained_or_wrong_scope():
    old=[{"actual_ids":[11],"actual_inspected_records":2}]
    assert _fresh_recall_hit([11],[11],old,1)==([],[])
    new=old+[{"kind":"ppr","ranked_ids":[11]},{"actual_ids":[12,11],"actual_inspected_records":3}]
    assert _fresh_recall_hit([11],[11],new,1)==([11],[2])
    assert _fresh_recall_hit([12],[11],new,1)==([],[])
    assert _fresh_recall_hit([11],[],new,1)==([],[])
    assert _fresh_recall_hit([11],[11],new,2)==([11],[2])
    with pytest.raises(ValueError):_fresh_recall_hit([11],[11],new,-1)
    with pytest.raises(ValueError):_fresh_recall_hit([11],[11],new,True)

def test_explicit_dwell_default_and_bound():
    assert NativeRetryPolicy().retry_dwell=="fixed"
    assert NativeRetryPolicy(retry_dwell="first_hit").retry_dwell=="first_hit"
    with pytest.raises(ValueError):NativeRetryPolicy(retry_dwell="infinite")

def test_archived_real_dwell_controls_recompute():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_native_retry_dwell_audit import audit
    base=Path(__file__).resolve().parents[1]/"docs/archive"
    for cohort in ("repeat","fresh"):
        buf=gzip.decompress((base/f"cam_phase100_native_retry_dwell_{cohort}_2026-12-28.json.gz").read_bytes())
        raw=json.loads(buf)
        saved=json.loads((base/f"cam_phase100_native_retry_dwell_{cohort}_audit_2026-12-28.json").read_text())
        assert not raw["G3_tested"] and not raw["release_permitted"]
        assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
        rows=audit(raw)
        for actual,previous in zip(rows,saved["rows"],strict=True):
            for name in ("seed","fit_rollouts","fit_ticks","fit_frames","arms","matched_eligible"):
                assert actual[name]==previous[name]
            for name in ("upper","lower","fit_margin","min_terminal_margin","terminal_drift"):
                assert actual["certificate"][name]==pytest.approx(previous["certificate"][name],abs=1e-8)
            assert actual["certificate"]["status"]==previous["certificate"]["status"]
            assert actual["certificate"]["writes"]==previous["certificate"]["writes"]==1
