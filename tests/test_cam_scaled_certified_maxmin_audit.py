"""Recorded larger native geometry and matched source/clock control contracts."""
import copy,gzip,json
from pathlib import Path
import pytest,torch
from tools.probes.cam_scaled_certified_maxmin_audit import audit,check_control

ROOT=Path(__file__).resolve().parents[1]/"docs/archive"

def test_actual_scaled_pilot_clock_and_unknown_source_controls():
    with gzip.open(ROOT/"cam_phase95_scaled_maxmin_pilot_2026-12-28.json.gz","rt",encoding="utf-8") as f:raw=json.load(f)
    result=audit(raw)
    assert result["actual_native_geometry_frames"]==446
    assert result["observed_active_zone_ids"]==[0,1,2,3]
    m=result["matched_actual_write_controls"]
    assert m["maxmin/expand_events"]["free_correct"]==m["maxmin/native_events"]["free_correct"]==3
    assert m["maxmin/expand_hold"]["native_direct_calls"]==0 and m["maxmin/expand_hold"]["free_correct"]==0
    assert m["maxmin/future"]["nonknown_positive"]==0 and m["maxmin/future"]["nonknown_nonempty"]==2
    f=raw["fixtures"][0];arm=f["arms"]["maxmin"]
    records=[{**a,**b} for a,b in zip(f["specs"],f["records"],strict=True)]
    W=torch.tensor(arm["projector"],dtype=torch.float32)
    hold=next(r for r in arm["controls"] if not r["token_events"] and r["world"]=="A")
    p=next(r for r in arm["evaluation"] if r["key"]==hold["key"] and r["world"]=="A")
    bad=copy.deepcopy(hold);bad["warm"][1]["token_index"]+=1
    with pytest.raises(AssertionError):check_control(bad,W,records,p,f["train_ticks"])
    future=arm["future"][0];p=next(r for r in arm["evaluation"] if r["key"]==future["key"] and r["world"]=="A")
    bad=copy.deepcopy(future);bad["observed"][0]["sources"]=[999]
    with pytest.raises(AssertionError):check_control(bad,W,records,p,f["train_ticks"])
    with gzip.open(ROOT/"cam_phase95_scaled_maxmin_fresh_2026-12-28.json.gz","rt",encoding="utf-8") as f:fresh=audit(json.load(f))
    assert fresh["actual_native_geometry_frames"]==1208 and fresh["observed_active_zone_ids"]==[0,1,2,3]
    assert fresh["primary"]["status_counts"]=={"certified_feasible":3}
    m=fresh["matched_actual_write_controls"]
    assert m["maxmin/expand_events"]["free_correct"]==5
    assert m["maxmin/native_events"]["free_correct"]==4
    assert m["maxmin/expand_hold"]["native_direct_calls"]==0 and m["maxmin/expand_hold"]["free_correct"]==1
    assert m["maxmin/future"]["nonknown_positive"]==0 and m["maxmin/future"]["nonknown_nonempty"]==2
    assert fresh["primary_answer_coverage_counts"]["maxmin/held"]["nonempty_without_complete_correct"]==4
    assert fresh["primary_answer_coverage_counts"]["source_pair/held"]["nonempty_without_complete_correct"]==0
