"""Small CPU controls for the detached source calibration model."""
from dataclasses import replace
import copy
import hashlib
import json

import numpy as np
import pytest

from ziwago.evaluation.mesh_source_reliability import build_target_step_source_pairs
from tools.probes.cam_research.cam_calibration import (
    CalibrationConfig, ReliabilityCalibration, SOURCES, fit_source_reliability,
)

ANCHOR = hashlib.sha256(b"native state + code synthetic fixture").hexdigest()
TRAIN = ("train-a", "train-b", "train-c", "train-d")
DEV = ("dev-a", "dev-b", "dev-c")
RESERVE = ("reserve-a", "reserve-b")


def _features(positive, *, source):
    d = dict(candidate_count=16, selected_count=8,
             top1_softmax_weight=.9 if positive else .2,
             normalized_entropy=.2 if positive else .9,
             top1_raw_gap=3. if positive else .05,
             selected_score_span=3.5 if positive else .2,
             status="measured_uncalibrated_scores",
             score_semantics="uncalibrated_context_score_distribution")
    if source == "ca3":
        d["score_semantics"] = "uncalibrated_apical_replay_scores; resonance_scales_mesh_cue"
    return d


def _case(family, case, position, positive, *, dev_reverse=False):
    # Build via the *actual* paired-row builder. The metadata attestation
    # reflects this synthetic fixture's identity; no native receipt claim.
    state = hashlib.sha256(f"{family}|{case}|{position}".encode()).hexdigest()
    context = {f"{s}_norm": .65 if s == "ca3" else 1. for s in SOURCES}
    context["source_score_diagnostics"] = {s: _features(positive, source=s) for s in SOURCES}
    context.update(ca3_match_resonance=.7, ca3_trace_status="unique")
    win = not positive if dev_reverse and family in DEV else positive
    on = {"position": position, "gold_token_id": 42, "pretarget_state_id": state,
          "snapshot_restored": True, "target_nll": 1. if win else 2.,
          "target_rank": 1 if win else 9, "mesh_context": context}
    off = {**on, "target_nll": 2. if win else 1., "target_rank": 9 if win else 1}
    rows = build_target_step_source_pairs(
        {s: {"on": [on], "off": [off]} for s in SOURCES}, prompt_group_id=family,
        group_identity="semantic_family")
    for row in rows:
        row["case_id"] = case
        row["source_anchor_sha256"] = ANCHOR
        row["capture"] = {"state_id_kind": "runtime_state_sha256",
                          "on_restored_state_id": state, "off_restored_state_id": state,
                          "on_eventful": True, "off_eventful": True}
    return rows


def _rows(*, dev_reverse=False, reserve=False):
    out = []
    for family in TRAIN + DEV + (RESERVE if reserve else ()):
        for j in range(4):
            # Two different case identities within each semantic family.
            case = f"{family}-paraphrase-{j//2}"
            pos = j % 2
            out.extend(_case(family, case, pos, j % 2 == 0, dev_reverse=dev_reverse))
    return out


def _fit(rows, **kwargs):
    opts = dict(source_anchor_sha256=ANCHOR, train_families=TRAIN,
                dev_families=DEV, reserve_families=RESERVE)
    return fit_source_reliability(rows, **(opts | kwargs))


def test_train_only_family_disjoint_fit_dev_beats_prior_and_roundtrip():
    rows = _rows(reserve=True)
    artifact = _fit(rows)
    assert artifact.accepted_sources == SOURCES
    assert artifact.status == "accepted_for_research"
    assert artifact.production_gate_active is False
    assert artifact.reserve_rows_ignored == 2*4*4
    for m in artifact.source_models:
        assert m.accepted
        assert m.train_rows == 16 and m.dev_rows == 12
        assert m.train_families == TRAIN and m.dev_families == DEV
        assert m.train_prior == pytest.approx(.5)
        assert m.baseline_dev.brier == pytest.approx(.25)
        assert m.calibrated_dev.brier < m.baseline_dev.brier
        assert m.calibrated_dev.log_loss < m.baseline_dev.log_loss
        assert m.dev_family_wins == len(DEV)
        assert len(m.coef) == len(m.mean) == len(m.feature_names)
        assert not any(name in m.feature_names for name in ("target_token", "nll", "source_improved_nll"))
    yes = next(r for r in rows if r["source"] == "tdr" and r["outcome"]["source_improved_nll"])
    no = next(r for r in rows if r["source"] == "tdr" and not r["outcome"]["source_improved_nll"])
    a = artifact.predict_gain("tdr", yes["features"], source_anchor_sha256=ANCHOR)
    b = artifact.predict_gain("tdr", no["features"], source_anchor_sha256=ANCHOR)
    assert 0 < b < .5 < a < 1
    replayed = ReliabilityCalibration.from_json(artifact.to_json())
    assert replayed == artifact
    assert replayed.to_json() == artifact.to_json()
    assert replayed.predict_gain("tdr", yes["features"], source_anchor_sha256=ANCHOR) == a
    assert artifact.predict_gain("tdr", yes["features"]) == 1.
    assert artifact.predict_gain("tdr", yes["features"], source_anchor_sha256="b"*64) == 1.
    assert artifact.predict("tdr", yes["features"]).reason == "source_anchor_unverified_or_mismatch"
    assert artifact.predict_gain("tdr", no["features"] | {"gold_token_id": 3},
                                 source_anchor_sha256=ANCHOR) == 1.


def test_reserve_payload_never_read_or_used_and_dev_reversal_abstains():
    rows = _rows(reserve=True)
    before = _fit(rows)
    for row in rows:
        if row["prompt_group_id"] in RESERVE:
            # Even malformed payloads cannot poison fitting/std/acceptance,
            # since reserve provenance only is inspected.
            row["features"] = {"gold_token_id":"LEAK_SENTINEL"}
            row["outcome"] = {"target_nll": float("nan")}
    after = _fit(rows)
    assert before == after
    assert "LEAK_SENTINEL" not in after.to_json()
    reversed_art = _fit(_rows(dev_reverse=True))
    assert reversed_art.accepted_sources == ()
    for m in reversed_art.source_models:
        assert m.reason == "dev_did_not_beat_constant"
        assert m.coef == () and m.intercept is None
        assert m.calibrated_dev.brier > m.baseline_dev.brier
    assert reversed_art.predict_gain("tdr", rows[0]["features"],
                                     source_anchor_sha256=ANCHOR) == 1.


def test_family_balanced_prior_invariant_to_long_case_family_duplication():
    rows = _rows()
    initial = _fit(rows)
    # Replicating an entire family's balanced content under distinct admitted
    # cases cannot dominate the family-balanced model.
    duplicated = copy.deepcopy(rows)
    for r in list(rows):
        if r["prompt_group_id"] == TRAIN[0]:
            r2 = copy.deepcopy(r)
            new_state = hashlib.sha256((r2["pretarget_state_id"]+"duplicate").encode()).hexdigest()
            r2["case_id"] += "-extra"
            r2["pretarget_state_id"] = new_state
            r2["capture"]["on_restored_state_id"] = new_state
            r2["capture"]["off_restored_state_id"] = new_state
            duplicated.append(r2)
    result = _fit(duplicated)
    for a,b in zip(initial.source_models, result.source_models):
        assert a.train_prior == pytest.approx(b.train_prior)
        np.testing.assert_allclose(a.coef, b.coef, atol=1e-9)
        np.testing.assert_allclose(a.mean, b.mean, atol=1e-9)


def test_eventless_unavailable_and_missing_not_fake_samples():
    rows = _rows()
    idxs = [i for i,r in enumerate(rows) if r["source"] == "tdr" and r["prompt_group_id"] in TRAIN]
    rows[idxs[0]]["capture"]["off_eventful"] = False
    rows[idxs[1]]["capture"]["on_eventful"] = None
    rows[idxs[2]]["features"].update(cue_available=False, cue_norm=0.)
    rows[idxs[3]]["features"]["normalized_entropy"] = None
    rows[idxs[4]]["outcome"] = None
    art = _fit(rows)
    m = art.model_for("tdr")
    assert m.train_rows == 11 and not m.accepted
    assert dict(m.train_skipped) == {"eventless_pair":1, "eventfulness_unobserved":1,
                                    "source_unavailable":1, "missing_pretarget_feature":1,
                                    "missing_outcome":1}
    assert art.predict_gain("tdr", rows[idxs[5]]["features"],
                            source_anchor_sha256=ANCHOR) == 1.


def test_prediction_missing_features_and_trace_only_use_unit_baseline():
    rows = _rows()
    artifact = _fit(rows)
    row = next(r for r in rows if r["source"] == "ca3")
    query = row["features"]
    assert artifact.predict("ca3", query, source_anchor_sha256=ANCHOR).status == "research_candidate"
    missing = dict(query, measured_match_resonance=None)
    assert artifact.predict("ca3", missing, source_anchor_sha256=ANCHOR).reason == "missing_pretarget_feature"
    dormant = dict(query, source_status="inactive")
    assert artifact.predict_gain("ca3", dormant, source_anchor_sha256=ANCHOR) == 1.
    contrary = dict(query, cue_available=False)
    assert artifact.predict_gain("ca3", contrary, source_anchor_sha256=ANCHOR) == 1.


@pytest.mark.parametrize("mutate", [
    lambda r: r.update(pretarget_state_id="not-a-sha"),
    lambda r: r.update(group_identity="pair_proxy"),
    lambda r: r.update(same_state=False),
    lambda r: r.update(source_anchor_sha256="b"*64),
    lambda r: r.update(source_on_condition="mesh_only"),
    lambda r: r.update(capture=None),
    lambda r: r["capture"].update(state_id_kind="synthetic_case_hash"),
    lambda r: r["capture"].update(off_restored_state_id="c"*64),
    lambda r: r["capture"].update(on_eventful=1),
    lambda r: r["features"].update(target_token=42),
    lambda r: r["features"].update(cue_available=False),
    lambda r: r["features"].update(response_position=999),
    lambda r: r["features"].update(top1_softmax_weight=float("nan")),
    lambda r: r["outcome"].update(source_improved_nll=False),
    lambda r: r["outcome"].update(nll_on=float("inf")),
])
def test_bad_provenance_target_leak_or_nonfinite_rejected(mutate):
    rows = _rows()
    mutate(rows[0])
    with pytest.raises(ValueError):
        _fit(rows)


def test_duplicate_case_pair_and_split_rejected():
    rows = _rows()
    with pytest.raises(ValueError):
        _fit([*rows, rows[0]])
    with pytest.raises(ValueError):
        _fit(rows, dev_families=(*DEV, TRAIN[0]))
    abandoned = copy.deepcopy(rows)
    abandoned[0]["prompt_group_id"] = DEV[0]
    with pytest.raises(ValueError):
        _fit(abandoned)
    inconsistent = copy.deepcopy(rows)
    inconsistent[1]["pretarget_state_id"] = "d"*64
    inconsistent[1]["capture"]["on_restored_state_id"] = "d"*64
    inconsistent[1]["capture"]["off_restored_state_id"] = "d"*64
    with pytest.raises(ValueError):
        _fit(inconsistent)


def test_artifact_tamper_and_immutable_shapes():
    art = _fit(_rows())
    body = json.loads(art.to_json())
    body["source_models"][0]["coef"][0] += 1
    with pytest.raises(ValueError):
        ReliabilityCalibration.from_json(json.dumps(body))
    with pytest.raises(AttributeError):
        art.source_models[0].accepted = False
    with pytest.raises(TypeError):
        art.source_models[0].coef[0] = 9


def test_families_not_just_rows_required():
    rows = _rows()
    few = [r for r in rows if r["prompt_group_id"] not in TRAIN[2:]]
    art = _fit(few)
    assert all(m.reason == "insufficient_independent_train_evidence" for m in art.source_models)


def test_explicit_config_smaller_pilot_still_requires_two_independent_families():
    cfg = CalibrationConfig(min_train_families=2, min_dev_families=2,
                            min_train_rows=4, min_dev_rows=4, min_label_families=1)
    rows = _rows()
    rows = [r for r in rows if r["prompt_group_id"] in TRAIN[:2]+DEV[:2]]
    artifact = _fit(rows, train_families=TRAIN[:2], dev_families=DEV[:2], config=cfg)
    assert artifact.accepted_sources == SOURCES
    with pytest.raises(ValueError):
        replace(cfg, min_train_families=1)


def test_dev_moments_never_fit_and_receipt_permutation_is_reproducible():
    rows = _rows(reserve=True)
    artifact = _fit(rows)
    permutation = np.random.default_rng(42).permutation(len(rows))
    assert _fit([rows[i] for i in permutation]).to_json() == artifact.to_json()
    modified = copy.deepcopy(rows)
    for row in modified:
        if row["prompt_group_id"] in DEV:
            row["features"]["normalized_entropy"] *= .9
    other = _fit(modified)
    for original, shifted in zip(artifact.source_models, other.source_models):
        assert original.accepted and shifted.accepted
        assert original.mean == shifted.mean and original.scale == shifted.scale
        assert original.coef == shifted.coef and original.intercept == shifted.intercept


def test_entirely_missing_feature_payload_counts_as_missing_not_zero():
    rows = _rows()
    rows[0]["features"] = None
    model = _fit(rows).model_for(rows[0]["source"])
    assert dict(model.train_skipped) == {"missing_pretarget_features":1}
    assert model.train_rows == 15
