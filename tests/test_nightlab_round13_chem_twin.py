"""Offline twin evaluated only against actual native chemistry trajectories."""
from copy import deepcopy

import numpy as np
import pytest
import torch

from tools.probes.nightlab_round13_chem_twin import (
    CASES,collect,flow,fit,predict_ridge,vector,evaluate,gate,reward_only,downstream,
)


@pytest.fixture(scope="module")
def observed():
    torch.set_num_threads(1)
    names={"train-a","test-a","test-switch","test-rem"}
    return {case[0]:collect(case,verify=case[0] in {"test-a","test-switch"})
            for case in CASES if case[0] in names}


def test_native_observer_is_exact_same_owner_read_only(observed):
    for name in ("test-a","test-switch"):
        ep=observed[name]
        assert ep["observed_matches_plain"]
        assert ep["observed_hashes"]==ep["plain_hashes"]
        assert len(ep["observed_hashes"])==6


def test_known_fixed_phase_flow_predicts_real_signed_reward_and_raw_gate(observed):
    ep=observed["test-a"]
    for row in ep["records"]:
        pred=flow(row["pre"],row,ep["p"],ep["cfg"])
        assert pred is not None
        np.testing.assert_array_equal(vector(reward_only(row["pre"],row,ep["p"])),vector(row["after_reward"]))
        assert row["pre"]["tick"]==row["after_reward"]["tick"]
        assert row["pre"]["time_ms"]==row["after_reward"]["time_ms"]
        np.testing.assert_allclose(vector(downstream(pred,row)),vector(row["full_post"]),rtol=0.,atol=1e-12)
        np.testing.assert_allclose(vector(pred),vector(row["raw_after"]),rtol=0.,atol=1e-12)
        assert abs(gate(pred,ep["cfg"])-row["advance_raw_gate"])<1e-12
        for k in ("tick","time_ms","phase","phase_elapsed_ms"):
            assert pred[k]==row["raw_after"][k]
    assert ep["records"][0]["rpe"]<0.
    assert ep["records"][0]["after_reward"]["da_phasic"]<0.


def test_actual_phase_switch_is_not_scored_as_fixed_phase_prediction(observed):
    ep=observed["test-switch"]
    row=ep["records"][0]
    assert row["pre"]["phase"]=="nrem" and row["raw_after"]["phase"]=="rem"
    assert flow(row["pre"],row,ep["p"],ep["cfg"]) is None
    for row in ep["records"][1:]:
        pred=flow(row["pre"],row,ep["p"],ep["cfg"])
        assert pred is not None and pred["phase"]=="rem"
        assert pred["tick"]==row["raw_after"]["tick"]
        np.testing.assert_allclose(vector(pred),vector(row["raw_after"]),rtol=0.,atol=1e-12)


def test_empirical_model_abstains_on_unseen_signed_reward_and_REM(observed):
    train=observed["train-a"]["records"]
    model=fit(train)
    assert model["phases"]==["awake"]
    _,ok=predict_ridge(train[0]["pre"],train[0],model)
    assert ok
    for name in ("test-a","test-rem"):
        row=observed[name]["records"][0]
        _,ok=predict_ridge(row["pre"],row,model)
        assert not ok
    with pytest.raises(ValueError,match="training episodes"):
        fit(train+observed["test-a"]["records"])


def test_unsupported_numerical_domain_is_not_extrapolated(observed):
    ep=observed["test-a"]
    sample=ep["records"][0]
    for category in ("dt","load","state","reward"):
        row=deepcopy(sample)
        if category=="dt":row["inputs"]["dt_ms"]=2.
        elif category=="load":row["inputs"]["effective_load"][0]=-1.
        elif category=="state":row["pre"]["atp"][0]=1.01
        else:row["rpe"]=1.1
        assert flow(row["pre"],row,ep["p"],ep["cfg"]) is None


def test_conditioned_window_separates_raw_chemistry_from_unmodeled_live_interoception(observed):
    r=evaluate(list(observed.values()))["test"]["test-a"]
    m=r["metrics"]
    assert m["physics"]["macro_scaled_rmse"]<1e-12
    assert m["physics_full_post"]["macro_scaled_rmse"]>1e-6
    assert m["physics_post_conditioned_actuator"]["macro_scaled_rmse"]<1e-12
    assert m["physics_window_raw"]["macro_scaled_rmse"]>1e-6
    assert m["physics_window_conditioned_prior_actuator"]["macro_scaled_rmse"]<1e-12
    assert m["reward_aware_persistence"]["macro_scaled_rmse"]>1e-6
