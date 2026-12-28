"""Selection-only regression; toy dictionaries are not native evidence."""
import pytest
from tools.probes.cam_retry_bank_selection import choose_retry_rows


def toy(key,world,state,*,native=True,feature=None,supported=False,eventful=True):
    ids=[9]
    return dict(key=key,world=world,retry=True,label="next",expected="known",
        bucket_mode="native" if native else "expand",decision={"status":"known","allowed_ids":ids},
        cues=[{"state":state,"scope_status":"known","supported":supported,
               "gate_attempts":int(state=="searched_miss"),"actual_direct_calls_at_cue":int(state=="searched_miss")}],
        conditional=[{"eventful":eventful,"feature_sha256":f"{feature or world}-{i}"} for i in range(2)])


def test_select_native_strata_and_no_duplicate_features():
    old=[toy(j,f"hold-{j}","pending",native=False) for j in range(4)]
    strict=[toy(0,"miss-a","searched_miss"),toy(0,"miss-b","searched_miss"),
            toy(1,"miss-c","searched_miss"),toy(2,"pending-c","pending"),toy(3,"pending-d","pending"),
            toy(3,"duplicate","searched_miss",feature="miss-a")]
    picked=choose_retry_rows(old,strict,budget=4,train_keys=(0,1,2,3))
    assert [(r["key"],r["world"]) for r in picked]==[(0,"miss-a"),(1,"miss-c"),(2,"pending-c"),(3,"pending-d")]
    assert len({tuple(o["feature_sha256"] for o in r["conditional"]) for r in picked})==4


def test_reject_held_keys_and_invalid_native_scope_and_keep_budget():
    with pytest.raises(ValueError):choose_retry_rows([], [toy(4,"held","pending")],budget=1,train_keys=(0,1,2,3))
    with pytest.raises(ValueError):choose_retry_rows([], [toy(0,"foreign","pending",native=False)],budget=1,train_keys=(0,1,2,3))
    with pytest.raises(ValueError):choose_retry_rows([], [],budget=9,train_keys=(0,1,2,3))
    rows=[toy(0,"valid","pending"),toy(1,"unsupported","searched_miss",supported=True),toy(2,"eventless","pending",eventful=False)]
    assert choose_retry_rows([],rows,budget=4,train_keys=(0,1,2,3))==rows[:1]


def test_real_retry_bank_matched_archives():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_native_retry_bank_audit import audit
    base=Path(__file__).resolve().parents[1]/"docs/archive"
    cohorts={}
    for cohort in ("repeat","fresh"):
        buf=gzip.decompress((base/f"cam_phase102_native_retry_bank_{cohort}_2026-12-28.json.gz").read_bytes())
        raw=json.loads(buf);saved=json.loads((base/f"cam_phase102_native_retry_bank_{cohort}_audit_2026-12-28.json").read_text())
        assert not raw["G3_tested"] and not raw["release_permitted"]
        assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
        rows=json.loads(json.dumps(audit(raw)));cohorts[cohort]=rows
        for a,b in zip(rows,saved["rows"],strict=True):
            for name in ("seed","budget","picked","native_count","native_searched","states","actual_fit_rollouts","actual_fit_ticks","actual_fit_frames"):
                assert a[name]==b[name]
            for arm in ("original","aligned"):
                x,y=a["arms"][arm],b["arms"][arm]
                assert x["arms"]==y["arms"] and x["matched_eligible"]==y["matched_eligible"]
                assert x["certificate"]["upper"]==pytest.approx(y["certificate"]["upper"],abs=1e-8)
                assert x["certificate"]["writes"]==y["certificate"]["writes"]==1
    def total(bank,key,co=("repeat","fresh")):
        return sum(r["arms"][bank]["arms"]["learned_phase_aligned"][key] for s in co for r in cohorts[s])
    assert total("original","actual_retry")==14 and total("aligned","actual_retry")==12
    assert total("original","known_supported_exact")==19 and total("aligned","known_supported_exact")==17
    assert total("original","missed_action")==2 and total("aligned","missed_action")==4
    assert total("original","invalid_halt")==total("aligned","invalid_halt")==28
    assert total("original","known_supported_exact",("fresh",))==total("aligned","known_supported_exact",("fresh",))==10
    assert total("original","missed_action",("fresh",))==0 and total("aligned","missed_action",("fresh",))==2
