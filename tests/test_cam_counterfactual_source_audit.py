"""Audit contract for actual recorded same-query source interventions."""
import copy
import gzip
import json
from pathlib import Path
import pytest
from tools.probes.cam_counterfactual_source_audit import audit

RAW=Path(__file__).resolve().parents[1]/"docs/archive/cam_phase92_counterfactual_pilot_2026-12-28.json.gz"

def _load():
    with gzip.open(RAW,"rt",encoding="utf-8") as f:return json.load(f)

def test_actual_native_counterfactual_source_audit_and_fail_closed():
    raw=_load();out=audit(raw)
    assert out["immediate/native"]["direct_calls"]==0
    assert out["cue_hold4/native"]["eventful_first"]==10
    assert out["cue_events4/expand"]["direct_calls"]>0
    assert out["cue_events4/expand"]["known_first_pos"]==4
    assert out["cue_events4/expand"]["both_correct"]==0
    assert out["cue_events4/expand"]["nonknown_first_pos"]==0
    for mutation in ("wrong_context","wrong_scope","wrong_clock","unscoped_leak"):
        bad=copy.deepcopy(raw);rows=bad["fixtures"][0]["results"]
        if mutation=="wrong_context":
            rows[0]["expected"]="inadmissible"
        elif mutation=="wrong_scope":
            row=next(x for x in rows if x["regime"]=="cue_events4" and x["world"]=="conflict")
            row["arms"]["expand"]["observed"][0]["meta"]["mesh_source_episode_ids"]=[999]
        elif mutation=="wrong_clock":
            row=next(x for x in rows if x["regime"]=="cue_events4")
            row["arms"]["expand"]["warm"][0]["theta_after"]+=1
        else:
            row=next(x for x in rows if x["world"]=="B")
            row["arms"]["unscoped"]["free"]["observed_output"]="different"
        with pytest.raises(AssertionError):audit(bad)
    with gzip.open(RAW.with_name("cam_phase92_counterfactual_source_2026-12-28.json.gz"),"rt",encoding="utf-8") as f:
        fresh=audit(json.load(f))
    assert sum(x["rollouts"] for x in fresh.values())==270
    assert sum(x["immediate_eos"] for x in fresh.values())==270
    assert fresh["cue_events4/native"]["known_first_pos"]==2
    assert fresh["cue_events4/expand"]["known_first_pos"]==12
    assert fresh["cue_events4/expand"]["both_first_pool_positive"]==6
    assert fresh["cue_events4/expand"]["first_logits_different"]==6
    assert fresh["cue_events4/expand"]["first_argmax_different"]==0
    assert fresh["cue_events4/expand"]["nonknown_first_pos"]==0
    assert fresh["cue_events4/expand"]["both_correct"]==0
