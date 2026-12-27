"""Wave39: independent native gate plan/evidence ownership, real CPU ticks."""
import copy

import pytest
import torch

from test_v19_spiking_language import tiny_core
from test_trainer_handoff import make_plan
from ziwago.organism.trainer_handoff import (
    HandoffError, data_sha256, export_module, make_candidate, run_staged_trial,
    _score_cases, verify_original,
)


def native_core():
    c = tiny_core()
    cfg = copy.deepcopy(c.life.cfg)
    cfg.ticks_per_token = 1
    c.enable_integrated_organism(cfg)
    # Controlled real eventful fixture; no mocked clock or spike raster.
    for col in c.moe_cortex.columns:
        col.pyr.cfg.stochastic = False
        col.pyr.cfg.c_m = .1
        col.pyr.cfg.refractory = 0
        col.w_ff.w_slow.fill_(2.)
        col.w_ff.mask.fill_(True)
        col.w_ff.enable_block_sparse = False
    c.spiking_language_loop.ensure_tokens([7, 9])
    return c


def native_fixture(*, max_norm=100.):
    c = native_core()
    l = c.spiking_language_loop
    plan = make_plan()
    plan["settling_ticks"] = plan["stable_ticks"] = 1
    for row in plan["zone_corridors"]:
        row.update(min=0., max=1.)
    plan["feature_norm_corridors"]["decoder"].update(min=0., max=max_norm)
    exported = export_module(c, "decoder_sll", plan)
    candidate = make_candidate(exported, {"w_projector": torch.nn.functional.normalize(-l.w_projector,dim=0)},
        learning_rule_id="bptt-v1", live_refinement_mode="chemistry_gain_only",
        pretrain_seconds=10., training_case_ids=["fit-0"])
    return c, plan, exported, candidate


def tick(core):
    out = core.life.tick(core, torch.ones(64)*3.)
    frame = out.zone_event_frames[0]
    features = core.spiking_language_loop.cortical_features(out)
    assert core.spiking_language_loop.last_spike_nonzero
    return frame, features


def warmup(core, ids, n):
    result = []
    for _ in range(n):
        frame, feat = tick(core)
        result.append({"tick": frame.tick_id, "case_id": ids[0], "seconds": .01,
            "zones": [{"zone": z, "active": z in frame.active_zone_ids,
                       "rate": float(frame.spikes_by_zone[z].float().mean())} for z in range(2)],
            "feature_norms": {"decoder": float(feat.norm())}})
    return result


def probe(core, case_id):
    _, x = tick(core)
    return {"eventful": True, "score": 1., "observed_output": str(int(x.argmax()))}


@pytest.mark.parametrize("at_candidate", [False, True])
def test_native_pinned_threshold_drift_aborts_and_restores_exact_state(at_candidate):
    c, plan, exported, candidate = native_fixture()
    anchor = data_sha256(c.export_runtime_state())
    calls = 0
    def drifting(core, case_id):
        nonlocal calls
        calls += 1
        row = probe(core, case_id)
        if case_id == "heldout-0":
            row["score"] = .4
            if (calls > 3) == at_candidate:
                plan["min_heldout_score"] = 0.
        return row
    with pytest.raises(HandoffError, match="Acceptance plan changed during staged trial"):
        run_staged_trial(c, exported, candidate, plan, probe=drifting, advance_warmup=warmup,
            evaluation_dataset_sha256=plan["dataset_sha256"], disposable=True)
    assert data_sha256(c.export_runtime_state()) == anchor
    verify_original(c, exported, candidate)


def test_native_warmup_row_is_owned_before_next_callback():
    # Physical first tick norm ~1.059, next tick ~1.030. The only possible
    # declared acceptance is x=1; rewriting old evidence must not produce x=0.
    c, plan, exported, candidate = native_fixture(max_norm=1.04)
    before = data_sha256(c.export_runtime_state())
    returned = []
    def reuse(core, ids, n):
        rows = warmup(core, ids, n)
        if returned:
            assert returned[0]["feature_norms"]["decoder"] > 1.04
            assert rows[0]["feature_norms"]["decoder"] < 1.04
            returned[0]["feature_norms"]["decoder"] = rows[0]["feature_norms"]["decoder"]
        returned.extend(rows)
        return rows
    result = run_staged_trial(c, exported, candidate, plan, probe=probe, advance_warmup=reuse,
        evaluation_dataset_sha256=plan["dataset_sha256"], disposable=True)
    assert result["status"] == "PASS_STAGED_GATES" and result["x_ticks"] == 1
    assert result["warmup_trace"][0]["feature_norms"]["decoder"] > 1.04
    assert result["warmup_trace"][0]["feature_norms"]["decoder"] != returned[0]["feature_norms"]["decoder"]
    assert data_sha256(c.export_runtime_state()) == before


def test_native_output_live_view_snapshotted_before_rollback_and_reuse():
    c = native_core()
    before = data_sha256(c.export_runtime_state())
    captured = []
    actual = []
    reused = {"score": 1., "eventful": True, "observed_output": {}}
    def read(core, case):
        tick(core)
        live = core.moe_cortex.columns[0].pyr.ca
        actual.append(live.clone())
        reused["observed_output"].update(case=case, ca=live)
        captured.append(live)
        return reused
    result = _score_cases(c, ["first", "second"], read)
    assert data_sha256(c.export_runtime_state()) == before
    for i, key in enumerate(("first", "second")):
        row = result[key]["observed_output"]
        assert row["case"] == key and torch.equal(row["ca"], actual[i])
        assert row["ca"].data_ptr() != captured[i].data_ptr()


def test_export_and_candidate_own_their_normative_metadata():
    c, plan, exported, candidate = native_fixture()
    original_sha = data_sha256(exported)
    plan["zone_corridors"][0]["max"] = .2
    assert data_sha256(exported) == original_sha
    candidate["norm_corridors"]["zone_rates"][0]["max"] = .3
    assert data_sha256(exported) == original_sha
    assert candidate["manifest"]["norm_corridors"]["zone_rates"][0]["max"] == 1.
