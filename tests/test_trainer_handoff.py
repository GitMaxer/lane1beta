"""Pure protocol contracts; fakes are NOT evidence of neural assimilation."""
from contextlib import contextmanager
import copy
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from ziwago.organism.trainer_handoff import (
    HandoffError, PLAN_FORMAT, SAME_RULE_ID, data_sha256, export_module,
    make_candidate, validate_candidate, verify_original, stage_module, run_staged_trial,
)


class Loop:
    def __init__(self):
        self.architecture_id = "mesh-coincidence-v1-64x2-history"
        self.d_features = 516
        self.token_ids = [7, 9]
        self.w_projector = torch.eye(516, 2)


class StandIn:
    """Minimal native-snapshot-shaped fake, with an explicit logical clock."""
    def __init__(self, seed=17):
        self.seed = seed
        self.tokenizer_sha256 = "a" * 64
        self.chemistry = NS(tick=0)
        self.spiking_language_loop = Loop()
        self.moe_cortex = NS(n_columns=2, neurons_per_column=128,
            synaptic_mesh=NS(zone_connection_weights=torch.full((2, 2, 2), 0.5),
                            recurrent_connection_weights=torch.full((2, 2), 0.5)),
            w_router=torch.tensor([seed, 2.0]))
        self.memory = torch.tensor([3.0])
        self._evaluation_depth = 0

    def export_runtime_state(self, reuse_tensors=False, versions=None):
        mesh = self.moe_cortex.synaptic_mesh
        return {"runtime_version": 19, "core": {"seed": self.seed, "chemistry": self.chemistry.tick,
                    "memory": self.memory.clone(), "_evaluation_depth": self._evaluation_depth},
                "moe_cortex": {"state": {"attributes": {"w_router": self.moe_cortex.w_router.clone(),
                    "synaptic_mesh": {"attributes": {k: v.clone() for k,v in vars(mesh).items()}}}}},
                "spiking_language_loop": {"w_projector": self.spiking_language_loop.w_projector.clone(),
                                          "token_ids": list(self.spiking_language_loop.token_ids)}}

    @contextmanager
    def evaluation_context(self):
        before = self.chemistry.tick
        self._evaluation_depth += 1
        try:
            yield self
        finally:
            self.chemistry.tick = before
            self._evaluation_depth -= 1


def make_plan():
    return {"format": PLAN_FORMAT, "dataset_sha256": "d" * 64,
            "fit_case_ids": ["fit-0"], "warmup_case_ids": ["fit-0"],
            "heldout_case_ids": ["heldout-0"], "retention_case_ids": ["old-0", "old-1"],
            "settling_ticks": 2, "stable_ticks": 2, "min_heldout_score": 1.,
            "max_case_retention_drop": 0.,
            "zone_corridors": [{"zone": z, "samples": 20, "min": .01, "max": .1} for z in range(2)],
            "feature_norm_corridors": {"decoder": {"samples": 20, "min": .5, "max": 1.5}}}


def fixture():
    original = StandIn()
    plan = make_plan()
    exported = export_module(original, "decoder_sll", plan)
    proposal = {"w_projector": torch.eye(516, 2).flip(1)}
    candidate = make_candidate(exported, proposal, learning_rule_id="bptt-v1", live_refinement_mode="chemistry_gain_only",
                               pretrain_seconds=10., training_case_ids=["fit-0"])
    return original, plan, exported, candidate


def test_data_digest_does_not_confuse_dtype_shape_and_framing():
    assert data_sha256(torch.tensor([1., 2.])) != data_sha256(torch.tensor([1., 2.]).reshape(1,2))
    assert data_sha256(torch.tensor([1., 2.])) != data_sha256(torch.tensor([1., 2.], dtype=torch.bfloat16))
    assert data_sha256(["ab", "c"]) != data_sha256(["a", "bc"])
    assert data_sha256({"a": 1, "b": 2}) == data_sha256({"b": 2, "a": 1})


def test_export_excludes_heldout_labels_and_candidate_does_not_alias_original():
    original, _, exported, candidate = fixture()
    assert "heldout-0" not in str(exported)
    assert "old-0" not in str(exported)
    assert candidate["manifest"]["live_refinement_mode"] == "chemistry_gain_only"
    candidate["weights"]["w_projector"][0,0] = 1.
    assert torch.equal(original.spiking_language_loop.w_projector, torch.eye(516, 2))
    with pytest.raises(HandoffError, match="digest"):
        validate_candidate(exported, candidate)


def test_same_seed_different_live_state_is_rejected_before_assignment():
    original, _, exported, candidate = fixture()
    original.memory += 1
    before = original.spiking_language_loop.w_projector.clone()
    with pytest.raises(HandoffError, match="not the exact paused original"):
        verify_original(original, exported, candidate)
    assert torch.equal(before, original.spiking_language_loop.w_projector)


def test_wrong_rule_and_fit_case_leakage_rejected():
    _, plan, exported, candidate = fixture()
    with pytest.raises(HandoffError, match="chemistry_gain_only"):
        make_candidate(exported, candidate["weights"], learning_rule_id="bptt-v1", live_refinement_mode="same_rule_local",
                       pretrain_seconds=2., training_case_ids=["fit-0"])
    with pytest.raises(HandoffError, match="outside allocated fit"):
        make_candidate(exported, candidate["weights"], learning_rule_id=SAME_RULE_ID, live_refinement_mode="same_rule_local",
                       pretrain_seconds=2., training_case_ids=["heldout-0"])
    plan["warmup_case_ids"] = ["heldout-0"]
    with pytest.raises(HandoffError, match="disjoint"):
        export_module(StandIn(), "decoder_sll", plan)


def test_stage_requires_explicit_disposable_and_restores_exact_state():
    original, _, exported, candidate = fixture()
    before = data_sha256(original.export_runtime_state())
    with pytest.raises(HandoffError, match="disposable"):
        with stage_module(original, exported, candidate):
            pytest.fail("must not enter")
    with stage_module(original, exported, candidate, disposable=True) as receipt:
        assert receipt["non_slot_state_sha256"] == exported["organism"]["non_slot_state_sha256"]
        assert torch.equal(original.spiking_language_loop.w_projector, candidate["weights"]["w_projector"])
    assert data_sha256(original.export_runtime_state()) == before


def test_stage_detects_non_slot_mutation_and_exceptions_restore_target():
    original, _, exported, candidate = fixture()
    with pytest.raises(RuntimeError, match="abort"):
        with stage_module(original, exported, candidate, disposable=True):
            raise RuntimeError("abort")
    verify_original(original, exported, candidate)
    with pytest.raises(HandoffError, match="not the exact paused original"):
        with stage_module(original, exported, candidate, disposable=True):
            original.memory += 1
    assert torch.equal(original.spiking_language_loop.w_projector, exported["base_weights"]["w_projector"])


def probe(core, case_id):
    core.chemistry.tick += 1
    return {"score": 1., "eventful": True, "observed_output": f"fixture:{case_id}"}


def warmup(core, training_ids, n):
    assert training_ids == ("fit-0",)
    rows = []
    for i in range(n):
        core.chemistry.tick += 1
        z_active = core.chemistry.tick % 2
        rows.append({"tick": core.chemistry.tick, "case_id": training_ids[0], "seconds": .01,
                    "zones": [{"zone": z, "active": z == z_active, "rate": .05 if z == z_active else 0.}
                              for z in range(2)], "feature_norms": {"decoder": 1.}})
    return rows


def test_staged_trial_first_tick_and_per_case_retention_rejection():
    original, plan, exported, candidate = fixture()
    result = run_staged_trial(original, exported, candidate, plan, probe=probe, advance_warmup=warmup,
                              evaluation_dataset_sha256=plan["dataset_sha256"], disposable=True)
    assert result["status"] == "PASS_STAGED_GATES" and result["x_ticks"] == 0
    assert not result["assimilation_claimed"] and result["original_stage_state_restored"]
    def degrading(core, case_id):
        row = probe(core, case_id)
        if case_id == "old-0" and core.spiking_language_loop.w_projector[1,0] == 1:
            row["score"] = 0.
        return row
    result = run_staged_trial(original, exported, candidate, plan, probe=degrading, advance_warmup=warmup,
                              evaluation_dataset_sha256=plan["dataset_sha256"], disposable=True)
    assert result["status"] == "REJECTED_STAGED_GATES" and result["x_ticks"] is None
    assert result["endpoint_gates"][-1]["retention_failures"] == ["old-0"]
    verify_original(original, exported, candidate)


def test_staged_trial_missing_zone_and_dataset_mismatch_rejected():
    original, plan, exported, candidate = fixture()
    def one_zone(core, ids, n):
        rows = warmup(core, ids, n)
        for row in rows:
            row["zones"][1] = {"zone": 1, "active": False, "rate": 0.}
            row["zones"][0] = {"zone": 0, "active": True, "rate": .05}
        return rows
    result = run_staged_trial(original, exported, candidate, plan, probe=probe, advance_warmup=one_zone,
                              evaluation_dataset_sha256=plan["dataset_sha256"], disposable=True)
    assert result["status"] == "REJECTED_STAGED_GATES"
    assert result["stable_suffix_corridors"]["missing_zones"] == [1]
    with pytest.raises(HandoffError, match="dataset digest"):
        run_staged_trial(original, exported, candidate, plan, probe=probe, advance_warmup=warmup,
                         evaluation_dataset_sha256="e"*64, disposable=True)


def test_candidate_cli_make_verify_without_organism(tmp_path):
    _, _, exported, candidate = fixture()
    source, proposal, ids, target = [tmp_path / name for name in ("export.pt", "weights.pt", "ids.json", "candidate.pt")]
    torch.save(exported, source)
    torch.save(candidate["weights"], proposal)
    ids.write_text(json.dumps(["fit-0"]))
    command = [sys.executable, "tools/slot_reintegration_candidate.py"]
    subprocess.run(command + ["make", "--export", str(source), "--proposal", str(proposal), "--training-case-ids", str(ids),
        "--learning-rule-id", "bptt-v1", "--live-refinement-mode", "chemistry_gain_only", "--pretrain-seconds", "10", "--out", str(target)], check=True)
    result = subprocess.run(command + ["verify", "--export", str(source), "--candidate", str(target)], check=True, capture_output=True, text=True)
    assert json.loads(result.stdout)["live_import_performed"] is False
    assert torch.load(target, weights_only=True)["status"] == "CANDIDATE_ONLY_LIVE_GATES_NOT_RUN"
