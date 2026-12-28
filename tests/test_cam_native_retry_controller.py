import copy
import pytest
from ziwago.research.cam_native_retry_controller import NativeRetryPolicy,_exact_action,_choose

def row(state="searched_miss",status="known",ids=(27,31)):
    allowed=[1] if status=="known" else []
    cue=dict(position=0,scope_status=status,state=state,supported=state=="supported",
             source_ids=[1] if state=="supported" else [],gate_attempts=1 if state=="searched_miss" else 0,
             elapsed_hippo_ticks=4,blocked_hippo_ticks=3 if state=="searched_miss" else 4,
             actual_direct_calls_at_cue=1 if state=="searched_miss" else 0)
    return dict(cues=[cue],decision=dict(status=status,allowed_ids=allowed),
                receipts=[dict(actual_ids=[],actual_inspected_records=1)] if state=="searched_miss" else [],
                free=dict(decision_ids=list(ids),finish_reason="learned_eos" if ids and ids[-1]==31 else "no_mesh_event",
                          native_surface_verified=True,observed_output="next",
                          raw_decisions=[dict(eventful=True,argmax=x,selected=x,status="selected_by_search") for x in ids]))

def test_raw_exact_action_only_and_scope_gate():
    r=row();assert _exact_action(r["free"],27,31)
    p=NativeRetryPolicy()
    assert _choose(r,p,27,31)["admitted"]
    assert _choose(row("pending"),p,27,31)["admitted"]
    for ids in ((27,), (31,), (5,27,31), (27,5,31), (True,31)):
        assert not _exact_action(row(ids=ids)["free"],27,31)
    for state,status in (("supported","known"),("unknown","unknown"),("conflict","conflict"),("not_resident","known_not_resident")):
        d=_choose(row(state,status),p,27,31)
        assert not d["admitted"] and d["false_trip"]
    for k,v in (("eventful",False),("selected",5),("argmax",False),("status","no_mesh_event")):
        bad=copy.deepcopy(r);bad["free"]["raw_decisions"][0][k]=v
        assert not _choose(bad,p,27,31)["admitted"]
    bad=copy.deepcopy(r);bad["free"]["native_surface_verified"]=False
    assert not _choose(bad,p,27,31)["admitted"]
    bad=copy.deepcopy(r);bad["cues"][0]["actual_direct_calls_at_cue"]=0
    assert not _choose(bad,p,27,31)["admitted"]
    bad=copy.deepcopy(r);bad["receipts"]=[]
    assert not _choose(bad,p,27,31)["admitted"]

def test_comparator_scopes_and_bounded_policy():
    missed=row(ids=(5,31))
    assert _choose(missed,NativeRetryPolicy("learned"),27,31)["missed_action"]
    assert not _choose(missed,NativeRetryPolicy("learned"),27,31)["admitted"]
    assert _choose(missed,NativeRetryPolicy("eligible"),27,31)["admitted"]
    assert _choose(row("unknown","unknown"),NativeRetryPolicy("always"),27,31)["admitted"]
    assert not _choose(row(),NativeRetryPolicy("none"),27,31)["admitted"]
    with pytest.raises(ValueError):NativeRetryPolicy("recursive")
    with pytest.raises(ValueError):NativeRetryPolicy(recovery_windows=2)
    with pytest.raises(ValueError):NativeRetryPolicy(first_events=1)


def test_actual_native_controller_archive_equal_budget_and_negative_results():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_native_retry_controller_audit import audit
    base=Path(__file__).resolve().parents[1]/"docs/archive"
    rows={}
    for cohort in ("pilot","fresh"):
        buf=gzip.decompress((base/f"cam_phase99_native_retry_{cohort}_2026-12-28.json.gz").read_bytes())
        raw=json.loads(buf);saved=json.loads((base/f"cam_phase99_native_retry_{cohort}_audit_2026-12-28.json").read_text())
        assert saved["raw_sha256"]==hashlib.sha256(buf).hexdigest()
        rows[cohort]=audit(raw)
        for r,p in zip(rows[cohort],saved["rows"],strict=True):
            assert r["certificate"]["upper"]==pytest.approx(p["certificate"]["upper"],abs=1e-8)
            assert r["arms"]==p["arms"] and r["matched_eligible"]==p["matched_eligible"]
    p=rows["pilot"][0]["arms"]
    assert p["learned"]["actual_retry"]==4 and p["always"]["actual_retry"]==12
    assert p["learned"]["retry_to_correct"]==2
    assert p["learned"]["known_exact"]==p["always"]["known_exact"]==4
    a=rows["fresh"]
    assert len(a)==3 and all(r["certificate"]["writes"]==1 for r in a)
    def total(arm,key):return sum(r["arms"][arm][key] for r in a)
    assert total("learned","actual_retry")==7 and total("eligible","actual_retry")==11 and total("always","actual_retry")==36
    assert total("learned","false_trip")==0 and total("learned","missed_action")==4
    assert total("learned","known_supported_exact")==7 and total("none","known_supported_exact")==5
    assert total("learned","invalid_wrong_content")==4 and total("always","invalid_wrong_content")==0
    assert total("learned","physical_ticks")==452 and total("always","physical_ticks")==866
