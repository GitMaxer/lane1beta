"""Pure clock lookahead and bounded phase-aligned physical trial contract."""
import pytest
from ziwago.memory.dual_hippocampus import ThetaClock
from ziwago.research.cam_native_retry_controller import NativeRetryPolicy,_theta_snapshot,_next_native_gate


@pytest.mark.parametrize("cycle",[3.,7.5,8.,9.,16.])
def test_read_only_prediction_matches_native_token_clock(cycle):
    theta=ThetaClock(mode="token",cycle_steps=cycle)
    for i in range(64):
        snapshot=_theta_snapshot(theta)
        predicted=_next_native_gate(snapshot)
        assert _theta_snapshot(theta)==snapshot
        step=theta.step(token_event=True)
        assert predicted is step["retrieval_ready"]
        if predicted and i%3:theta.mark_retrieved()


def test_spent_gate_and_next_cycle():
    theta=ThetaClock(mode="token",cycle_steps=8.)
    for _ in range(4):theta.step(token_event=True)
    assert _next_native_gate(_theta_snapshot(theta)) is True
    theta.step(token_event=True);theta.mark_retrieved()
    assert _next_native_gate(_theta_snapshot(theta)) is False
    for _ in range(7):
        assert _next_native_gate(_theta_snapshot(theta)) is False
        theta.step(token_event=True)
    assert _next_native_gate(_theta_snapshot(theta)) is True


def test_non_token_clock_does_not_invent_alignment():
    for mode in ("baseline","fast"):
        theta=ThetaClock(mode=mode,cycle_steps=8.)
        assert _next_native_gate(_theta_snapshot(theta)) is None
    assert NativeRetryPolicy().retry_dwell=="fixed"
    assert NativeRetryPolicy(retry_dwell="phase_aligned").retry_dwell=="phase_aligned"
    with pytest.raises(ValueError):NativeRetryPolicy(retry_dwell="unbounded_phase")


def test_real_phase_alignment_archive():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_native_retry_phase_audit import audit
    base=Path(__file__).resolve().parents[1]/"docs/archive"
    cohorts={}
    for cohort in ("repeat","fresh"):
        buf=gzip.decompress((base/f"cam_phase101_native_retry_phase_{cohort}_2026-12-28.json.gz").read_bytes())
        raw=json.loads(buf)
        saved=json.loads((base/f"cam_phase101_native_retry_phase_{cohort}_audit_2026-12-28.json").read_text())
        assert not raw["G3_tested"] and not raw["release_permitted"]
        assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
        rows=audit(raw);cohorts[cohort]=rows
        for a,b in zip(rows,saved["rows"],strict=True):
            for name in ("seed","fit_rollouts","fit_ticks","fit_frames","arms","matched_eligible"):
                assert a[name]==b[name]
            assert a["certificate"]["upper"]==pytest.approx(b["certificate"]["upper"],abs=1e-8)
            assert a["certificate"]["writes"]==b["certificate"]["writes"]==1
    def total(arm,key,which=("repeat","fresh")):
        return sum(r["arms"][arm][key] for co in which for r in cohorts[co])
    assert total("learned_phase_aligned","recovered")==14
    assert total("learned_phase_aligned","retry_to_correct")==13
    assert total("learned_phase_aligned","known_supported_exact")==23
    assert total("learned_fixed","known_supported_exact")==13
    assert total("learned_first_hit","recovered")==0
    assert total("learned_phase_aligned","invalid_halt")==28
    assert total("learned_phase_aligned","physical_ticks")==764
    assert total("learned_phase_aligned","known_supported_exact",("fresh",))==14
    assert total("learned_phase_aligned","invalid_halt",("fresh",))==18
    assert total("eligible_phase_aligned","recovered")==17
