"""Contract tests, synthetic scores/receipts are not native language evidence."""
import copy
import pytest

from ziwago.organism.trainer_handoff import HandoffError, data_sha256
from ziwago.organism.trace_acceptance import (
    FORMAT, matched_fidelity_ratio, evaluate_trace_acceptance,
    validate_trace_acceptance_plan,
)


def plan():
    return {"format": FORMAT, "dataset_sha256": "d" * 64,
            "fit_case_ids": ["fit"], "warmup_case_ids": ["fit"],
            "heldout_case_ids": ["held"], "retention_case_ids": ["old"],
            "settling_ticks": 2, "stable_ticks": 2,
            "min_heldout_score": .6, "min_heldout_gain": .1,
            "max_case_retention_drop": .05, "min_fidelity_ratio": .25,
            "zone_corridors": [{"zone": z, "samples": 10, "min": .01, "max": .10}
                               for z in range(2)],
            "feature_norm_corridors": {"decoder": {"samples": 10, "min": .2, "max": 2.}}}


SLOTS = ["cortex/0", "cortex/1", "mesh", "decoder_sll"]


def scores(new_score, *, loss=1., old_score=.9):
    return {"held": {"score": new_score, "loss": loss, "positions": 5,
                      "eventful": True, "observed_output": "synthetic held", "physical_ticks": 4},
            "old": {"score": old_score, "loss": 1., "positions": 3,
                     "eventful": True, "observed_output": "synthetic old", "physical_ticks": 4}}


def trace():
    return [{"case_id": "fit", "tick": 100+i, "seconds": .01,
             "zones": [{"zone": z, "active": z == i % 2, "rate": .05 if z == i % 2 else 0.}
                       for z in range(2)],
             "feature_norms": {"decoder": 1.}}
            for i in range(1, 5)]


def report(p):
    arms = {}
    for arm, slots, score, loss in [
            ("no_op", [], .3, 2.), ("decoder_only", ["decoder_sll"], .7, 1.5),
            ("cortex_mesh_only", SLOTS[:-1], .45, 1.8), ("full", SLOTS, .9, 1.)]:
        arms[arm] = {"selected_slots": list(slots),
                     "probe": {"start_tick": 100, "endpoints": {str(k): scores(score, loss=loss) for k in [0,2,4]},
                               "learning_during_warmup": False, "warmup_trace": trace(),
                               "warmup_wall_seconds_by_offset": {"0":0., "2":.2, "4":.4}}}
    return {"status": "ATTRIBUTION_ONLY_NOT_ACCEPTED", "arms": arms,
            "original_restored": True, "assimilation_claimed": False,
            "plan_sha256": data_sha256(p), "dataset_sha256": p["dataset_sha256"],
            "runtime_sha256": "a" * 64, "bundle_sha256": "b" * 64,
            "reported_pretrain_seconds": 1.}


def judge(p, r, *, low=True):
    return evaluate_trace_acceptance(p, r, expected_plan_sha256=data_sha256(p),
        expected_dataset_sha256=p["dataset_sha256"], expected_runtime_sha256="a"*64,
        expected_bundle_sha256="b"*64, expected_native_slots=SLOTS,
        low_fidelity={"anchor":{"held":{"loss":3., "positions":5}},
                      "candidate":{"held":{"loss":1., "positions":5}}} if low else None)


def test_trace_four_arms_first_tick_pass_still_no_live_release():
    p = plan(); outcome = judge(p, report(p))
    assert outcome["status"] == "PASS_STAGED_GATES_REVIEW_ONLY"
    assert outcome["x_ticks"] == 0 and outcome["x_upper_bound_ticks"] == 0
    assert outcome["fidelity"]["ratio"] == .5
    assert outcome["full_minus_decoder_only_final_score"] == pytest.approx(.2)
    assert outcome["requires_live_retention_trial"]
    assert not outcome["assimilation_claimed"] and not outcome["release_permitted"]
    assert not outcome["online_learning_tested"]


def test_trace_missing_zone_censored_and_retention_per_case():
    p=plan(); r=report(p); arm=r["arms"]["full"]["probe"]
    for row in arm["warmup_trace"]:
        row["zones"]=[{"zone":0,"active":True,"rate":.05},{"zone":1,"active":False,"rate":0.}]
    result=judge(p,r)
    assert result["x_ticks"] is None and result["arms"]["full"]["settling"]["censored"]
    assert result["arms"]["full"]["settling"]["corridor"]["missing_zones"] == [1]
    r=report(p)
    r["arms"]["full"]["probe"]["endpoints"]["4"]["old"]["score"]=.7
    result=judge(p,r)
    assert result["x_ticks"] is None
    assert result["arms"]["full"]["endpoint_gates"][4]["retention_failures"] == ["old"]


def test_trace_late_endpoint_only_upper_bound_not_false_exact_x():
    p=plan(); p["max_warmup_to_pretrain_ratio"]=.1
    r=report(p)
    arm=r["arms"]["full"]["probe"]
    arm["warmup_trace"][0]["feature_norms"]["decoder"]=4.
    result=judge(p,r)
    assert result["x_ticks"] is None and result["x_upper_bound_ticks"] == 2
    assert result["arms"]["full"]["settling"]["status"] == "COARSE_UPPER_BOUND"
    assert not result["cost_gate_pass"] and result["status"].startswith("REJECTED")
    p["max_warmup_to_pretrain_ratio"]=.3
    r["plan_sha256"]=data_sha256(p)
    result=judge(p,r)
    assert result["cost_gate_pass"] and result["status"].startswith("PASS_STAGED")


def test_trace_wrong_inventory_clock_plan_and_silence_rejected():
    p=plan(); r=report(p)
    r["arms"]["decoder_only"]["selected_slots"]+=["mesh"]
    with pytest.raises(HandoffError,match="slot inventory"):
        judge(p,r)
    r=report(p); r["arms"]["full"]["probe"]["warmup_trace"][1]["tick"]+=1
    with pytest.raises(HandoffError,match="continuous physical tick"):
        judge(p,r)
    r=report(p); r["arms"]["full"]["probe"]["endpoints"]["0"]["held"]["eventful"]=False
    with pytest.raises(HandoffError,match="Eventless"):
        judge(p,r)
    r=report(p); r["arms"]["full"]["probe"]["start_tick"]+=1
    with pytest.raises(HandoffError,match="anchor"):
        judge(p,r)
    r=report(p); r["dataset_sha256"]="x"*64
    with pytest.raises(HandoffError,match="identity"):
        judge(p,r)
    p["warmup_case_ids"]=["held"]
    with pytest.raises(HandoffError,match="disjoint"):
        validate_trace_acceptance_plan(p)


def test_trace_active_silence_is_observed_but_outside_corridor():
    p=plan(); r=report(p)
    for row in r["arms"]["full"]["probe"]["warmup_trace"]:
        for z in row["zones"]:
            if z["active"]:
                z["rate"]=0.
    result=judge(p,r)
    assert result["arms"]["full"]["settling"]["censored"]
    assert not result["arms"]["full"]["settling"]["corridor"]["missing_zones"]


def test_trace_fidelity_no_evidence_or_nonpositive_prediction_never_passes():
    p=plan(); r=report(p)
    assert judge(p,r,low=False)["fidelity"]["status"] == "NOT_MEASURED"
    a={"x":{"loss":2., "positions":4}}
    b={"x":{"loss":1., "positions":4}}
    assert matched_fidelity_ratio(a,b,b,a,["x"])["ratio"] is None
    assert matched_fidelity_ratio(b,a,a,b,["x"])["recommendation"]=="SHRINK_AND_RECAPTURE"
    c=copy.deepcopy(b); c["x"]["positions"]=3
    with pytest.raises(HandoffError,match="denominator"):
        matched_fidelity_ratio(a,b,a,c,["x"])


def test_trace_wrapper_four_actual_stage_transactions_tiny_fixture():
    # Real Flat runtime and native slot transactions; fixture probe only
    # increments the explicit clock and inspects decoder weights. No actual
    # linguistic generation claim.
    import torch
    from test_v19_spiking_language import tiny_core
    from ziwago.organism.native_slot_bundle import export_native_bundle, make_native_bundle
    from ziwago.organism.trace_acceptance import run_trace_attribution

    c = tiny_core()
    c.spiking_language_loop.ensure_tokens([0, 1, 2, 31])
    source = export_native_bundle(c)
    proposed = copy.deepcopy(source["weights"])
    w = proposed["decoder_sll"]["w_projector"]
    w.zero_(); w[0,:] = 1.
    candidate = make_native_bundle(source, proposed, learning_rule_id="fixture-bptt",
                                   live_refinement_mode="chemistry_gain_only")
    p = plan()

    def probe(core, case):
        core.chemistry.tick += 1
        changed = torch.equal(core.spiking_language_loop.w_projector, w)
        return {"loss": 1. if changed and case == "held" else 2., "positions": 5,
                "score": .9 if case == "old" or changed else .3,
                "eventful": True, "observed_output": "clock fixture"}

    def warmup(core, ids, count):
        assert ids == ("fit",)
        rows = []
        for _ in range(count):
            core.chemistry.tick += 1
            tick = core.chemistry.tick
            rows.append({"case_id": "fit", "tick": tick, "seconds": .01,
                         "zones": [{"zone": z, "active": z == tick % 2, "rate": .05 if z == tick % 2 else 0.}
                                   for z in range(2)], "feature_norms": {"decoder": 1.}})
        return rows

    got = run_trace_attribution(c, source, candidate, p, probe=probe, advance_warmup=warmup,
        expected_plan_sha256=data_sha256(p), evaluation_dataset_sha256=p["dataset_sha256"],
        low_fidelity={"anchor":{"held":{"loss":3., "positions":5}},
                      "candidate":{"held":{"loss":1., "positions":5}}},
        disposable=True)
    assert got["attribution"]["arms"]["full"]["probe"]["endpoints"]["0"]["held"]["physical_ticks"] == 1
    assert got["gates"]["x_ticks"] == 0
    assert got["gates"]["status"] == "PASS_STAGED_GATES_REVIEW_ONLY"
    assert not got["gates"]["release_permitted"]
    assert export_native_bundle(c)["export_sha256"] == source["export_sha256"]
