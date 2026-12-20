from __future__ import annotations

import shutil
import random
import sys
import inspect
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_v19_spiking_language import tiny_core
from test_v20_organism_composition import build_flat
from test_organism_load import state_fingerprint
from ziwago.cortex.moe_cortex import export_runtime_tree, load_runtime_tree
from ziwago.core.synapse import SCAFFOLD_HARD
from ziwago.evaluation.gates import CHECKPOINT_SCHEMA_VERSION, validate_self_contained_checkpoint
from ziwago.organism.verified import SourceGroundingAuthority
from ziwago.scco import ShadowSession
import ziwago.organism.flat as flat_module


def test_evaluation_repairs_large_tensor_before_restoring_replaced_owner():
    core = tiny_core()
    core.evaluation_diagnostic_weight = torch.zeros(512, 512)
    before = core.evaluation_diagnostic_weight.clone()

    with pytest.raises(RuntimeError, match="disk-backed rollback restored"):
        with core.evaluation_context():
            old_owner = core.evaluation_diagnostic_weight
            old_owner.add_(1.0)
            core.evaluation_diagnostic_weight = torch.full_like(old_owner, 2.0)

    torch.testing.assert_close(core.evaluation_diagnostic_weight, before)


def test_evaluation_blocks_synapse_topology_and_epoch_baseline_writers():
    core = tiny_core()
    syn = core.moe_cortex.columns[0].w_rec
    syn.scaffold_state[syn.mask] = SCAFFOLD_HARD
    syn.pinned_block_mask = torch.zeros_like(syn.mask)
    before_mask = syn.mask.clone()
    before_scaffold = syn.scaffold_state.clone()
    before_pinned = syn.pinned_block_mask.clone()
    before_window = syn.chabc_window_ticks
    dialogue = core.dialogue_state
    before_observed_turn_count = dialogue.observed_turn_count
    before_observed_turns = list(dialogue.observed_turns)
    assert not hasattr(syn, "w_epoch0_snapshot")

    with core.evaluation_context():
        # These APIs have no `learn=` argument, so the legacy evaluation wrapper
        # had not recognized them as mutation-capable methods.
        assert syn.pin_top_block_sparse_lanes() is None
        syn.capture_epoch0_snapshot()
        assert syn.trigger_chabc_event(window_ticks=17) is None
        dialogue.record_observed_turn(
            "probe", "answer", grounded=False, evidence_kind="evaluation")

        torch.testing.assert_close(syn.mask, before_mask)
        torch.testing.assert_close(syn.scaffold_state, before_scaffold)
        torch.testing.assert_close(syn.pinned_block_mask, before_pinned)
        assert syn.chabc_window_ticks == before_window
        assert not hasattr(syn, "w_epoch0_snapshot")
        assert dialogue.observed_turn_count == before_observed_turn_count
        assert dialogue.observed_turns == before_observed_turns

    torch.testing.assert_close(syn.mask, before_mask)
    torch.testing.assert_close(syn.scaffold_state, before_scaffold)
    torch.testing.assert_close(syn.pinned_block_mask, before_pinned)
    assert syn.chabc_window_ticks == before_window


def test_source_grounding_authority_rejects_external_record_during_evaluation():
    authority = SourceGroundingAuthority(
        organism=SimpleNamespace(_evaluation_depth=1), world_graph=SimpleNamespace())
    with pytest.raises(RuntimeError, match="cannot be added during evaluation"):
        authority.add_record("prompt", "response", "evaluation_probe")
    assert authority.records == []
    assert authority.quarantine == []


def test_runtime_restore_preflights_rng_before_mutating_host_or_global_rng():
    core = tiny_core()
    core.seed = 19
    core.external_scco_epoch = 7
    snapshot = core.export_runtime_state()
    snapshot["core"]["seed"] = 991
    snapshot["rng"]["python"] = export_runtime_tree(random.Random(1234).getstate())
    alt_torch_rng = torch.Generator(device="cpu").manual_seed(5678)
    snapshot["rng"]["torch"] = alt_torch_rng.get_state()
    snapshot["rng"]["numpy"]["keys"] = torch.zeros(3, dtype=torch.int64)

    python_before = random.getstate()
    torch_before = torch.get_rng_state().clone()
    numpy_before = np.random.get_state()
    with pytest.raises(ValueError, match="invalid NumPy RNG state"):
        core.load_runtime_state(snapshot)

    assert core.seed == 19
    assert core.external_scco_epoch == 7
    assert random.getstate() == python_before
    torch.testing.assert_close(torch.get_rng_state(), torch_before)
    numpy_after = np.random.get_state()
    assert numpy_after[0] == numpy_before[0]
    assert np.array_equal(numpy_after[1], numpy_before[1])
    assert numpy_after[2:] == numpy_before[2:]


def test_runtime_restore_rejects_bad_object_tag_before_mutating_host():
    core = tiny_core()
    core.seed = 19
    core.external_scco_epoch = 7
    snapshot = core.export_runtime_state()
    snapshot["core"]["seed"] = 991
    snapshot["core"]["dialogue_state"]["__object__"] = "foreign.module:Unexpected"

    with pytest.raises(ValueError, match="Invalid runtime object tag"):
        core.load_runtime_state(snapshot)

    assert core.seed == 19
    assert core.external_scco_epoch == 7


def test_failed_checkpoint_preflight_preserves_loaded_checkpoint_identity():
    core = tiny_core()
    core.loaded_checkpoint_path = "previous-checkpoint.pt"
    snapshot = core.export_runtime_state()
    snapshot["core"]["dialogue_state"]["__object__"] = "foreign.module:Unexpected"
    payload = {"core_runtime_state": snapshot}

    with patch("ziwago.organism.flat.validate_self_contained_checkpoint",
               return_value={"schema_version": 1}):
        with pytest.raises(ValueError, match="Invalid runtime object tag"):
            core.load_self_contained_checkpoint(
                Path("candidate-checkpoint.pt"), preloaded_payload=payload)

    assert core.loaded_checkpoint_path == "previous-checkpoint.pt"


def test_failed_late_restore_rolls_back_runtime_and_external_epoch():
    core = tiny_core()
    core.external_scco_epoch = 7
    core.seed = 19
    core.rollback_large_probe = torch.arange(512 * 512, dtype=torch.float32).reshape(512, 512)
    before = core.export_runtime_state()
    snapshot = core.export_runtime_state()
    snapshot["core"]["seed"] = 991
    snapshot["core"]["rollback_large_probe"].add_(1.0)
    tensor_owner = core.rollback_large_probe

    original_load = core.moe_cortex.load_state_dict
    calls = 0

    def fail_once_after_cortical_apply(*args, **kwargs):
        nonlocal calls
        result = original_load(*args, **kwargs)
        calls += 1
        if calls == 1:
            raise RuntimeError("injected cortical commit failure")
        return result

    with patch.object(core.moe_cortex, "load_state_dict",
                      side_effect=fail_once_after_cortical_apply):
        with pytest.raises(RuntimeError, match="injected cortical commit failure"):
            core.load_runtime_state(snapshot)

    after = core.export_runtime_state()
    assert state_fingerprint(after) == state_fingerprint(before)
    assert core.rollback_large_probe is tensor_owner
    assert core.external_scco_epoch == 7


def test_failed_runtime_restore_retains_disk_before_image_if_rollback_fails():
    core = tiny_core()
    core.rollback_large_probe = torch.zeros(512, 512)
    snapshot = core.export_runtime_state()
    snapshot["core"]["rollback_large_probe"].fill_(1.0)
    original_load = core.moe_cortex.load_state_dict

    def fail_after_each_cortical_apply(*args, **kwargs):
        result = original_load(*args, **kwargs)
        raise RuntimeError("persistent injected cortical failure")

    with patch.object(core.moe_cortex, "load_state_dict",
                      side_effect=fail_after_each_cortical_apply):
        with pytest.raises(RuntimeError, match="rollback was incomplete"):
            core.load_runtime_state(snapshot)

    report = core._runtime_restore_failed
    artifact = Path(report["recovery_artifact"])
    assert artifact.is_file()
    assert artifact.stat().st_size >= 512 * 512 * 4
    shutil.rmtree(artifact.parent)


def test_failed_runtime_restore_preserves_recovery_backup_and_repairs_source():
    core = tiny_core()
    core.evaluation_diagnostic_weight = torch.zeros(512, 512)
    before = core.evaluation_diagnostic_weight.clone()
    rollback_error = RuntimeError("injected partial restore failure")

    with patch.object(core, "load_runtime_state", side_effect=rollback_error):
        with pytest.raises(RuntimeError, match="rollback could not restore.*backup retained"):
            with core.evaluation_context():
                core.evaluation_diagnostic_weight.add_(1.0)

    torch.testing.assert_close(core.evaluation_diagnostic_weight, before)
    artifact = Path(core._evaluation_rollback_artifact)
    assert artifact.is_file()
    assert artifact.stat().st_size >= before.numel() * before.element_size()
    shutil.rmtree(artifact.parent)
    del core._evaluation_rollback_artifact


def test_runtime_restore_keeps_distinct_saved_python_object_owners_distinct():
    left = SimpleNamespace(gain=1)
    right = SimpleNamespace(gain=2)
    saved = export_runtime_tree({"left": left, "right": right})
    collapsed_current_owner = SimpleNamespace(gain=0)

    restored = load_runtime_tree(
        {"left": collapsed_current_owner, "right": collapsed_current_owner},
        saved,
        _reuse_current_tensors=True,
    )

    assert restored["left"].gain == 1
    assert restored["right"].gain == 2
    assert restored["left"] is not restored["right"]


def test_constructor_rng_scope_restores_process_global_random_streams():
    class SeededThing:
        @flat_module._preserve_constructor_rng
        def __init__(self):
            random.seed(3)
            torch.random.default_generator.manual_seed(3)
            self.values = (random.random(), torch.rand(()).item())

    python_before = random.getstate()
    torch_before = torch.get_rng_state().clone()
    SeededThing()
    assert random.getstate() == python_before
    torch.testing.assert_close(torch.get_rng_state(), torch_before)


def test_cpu_thread_setting_is_opt_in_for_programmatic_construction():
    signature = inspect.signature(flat_module.ZiwagoPureSynapticDialogueOrganismV14.__init__)
    assert signature.parameters["cpu_threads"].default is None


def test_language_provenance_deduplicates_repeated_training_pair():
    owner = SimpleNamespace(language_memory_records=[], _language_memory_record_index={},
                            _language_memory_indexed_count=0)
    record = {"pair_id": "stable-pair", "prompt": "p", "response": "r",
              "training_status": "observed"}
    first = flat_module.ZiwagoPureSynapticDialogueOrganismV14._record_observed_training_pair(
        owner, record)
    again = flat_module.ZiwagoPureSynapticDialogueOrganismV14._record_observed_training_pair(
        owner, {**record, "observed_at": "later"})
    flat_module.ZiwagoPureSynapticDialogueOrganismV14._upgrade_training_record_status(
        owner, first, "fully_trained")
    flat_module.ZiwagoPureSynapticDialogueOrganismV14._upgrade_training_record_status(
        owner, again, "partially_trained")
    assert first == again == 0
    assert len(owner.language_memory_records) == 1
    assert owner.language_memory_records[0]["training_status"] == "fully_trained"


def test_checkpoint_metadata_cannot_replace_reserved_fields():
    payload = {"schema_version": "expected", "core_runtime_state": {"seed": 1}}
    before = dict(payload)
    with pytest.raises(ValueError, match="cannot replace checkpoint fields"):
        flat_module._merge_checkpoint_metadata(payload, {"schema_version": "spoofed"})
    assert payload == before
    flat_module._merge_checkpoint_metadata(payload, {"run_id": "trial-1"})
    assert payload["run_id"] == "trial-1"


def test_checkpoint_save_uses_unique_temporary_file_per_write(tmp_path, monkeypatch):
    organism = SimpleNamespace(
        _evaluation_depth=0,
        loaded_checkpoint_path=None,
        export_checkpoint_payload=lambda *args, **kwargs: ({"value": 1}, {}),
    )
    saved_paths = []

    def fake_save(payload, path):
        saved_paths.append(Path(path))
        Path(path).write_bytes(b"checkpoint")

    monkeypatch.setattr(flat_module.torch, "save", fake_save)
    target = tmp_path / "same.pt"
    for _ in range(2):
        flat_module.ZiwagoPureSynapticDialogueOrganismV14.save_self_contained_checkpoint(
            organism, target)
    assert saved_paths[0] != saved_paths[1]
    assert target.read_bytes() == b"checkpoint"
    assert not saved_paths[0].exists() and not saved_paths[1].exists()


def test_high_level_checkpoint_failure_rolls_back_and_preserves_input_payload(monkeypatch):
    core = tiny_core()
    core.seed = 19
    core.loaded_checkpoint_path = "previous.pt"
    snapshot = core.export_runtime_state(reuse_tensors=True)
    snapshot["core"]["seed"] = 991
    payload = {"core_runtime_state": snapshot, "w_dend_out": torch.ones(2)}
    original_keys = set(payload)
    original_snapshot = payload["core_runtime_state"]
    monkeypatch.setattr(flat_module, "validate_self_contained_checkpoint",
                        lambda *args, **kwargs: {"schema_version": 1})
    monkeypatch.setattr(core, "load_runtime_state",
                        lambda state, **kwargs: setattr(core, "seed", state["core"]["seed"]))
    with patch.object(core.dendritic_plateau_readout, "apply_checkpoint_overlay",
                      side_effect=RuntimeError("injected late overlay failure")):
        with pytest.raises(RuntimeError, match="injected late overlay failure"):
            core.load_self_contained_checkpoint(
                Path("candidate.pt"), preloaded_payload=payload)
    assert core.seed == 19
    assert core.loaded_checkpoint_path == "previous.pt"
    assert set(payload) == original_keys
    assert payload["core_runtime_state"] is original_snapshot


def test_outer_evaluation_reattaches_shared_role_dictionary_after_core_rollback():
    organism = build_flat(integrated=True)
    shared = {"SUBJ": {"entity": torch.ones(64)}}
    organism.content_form_role_dictionary = shared
    organism.core_organism.role_filler_binder.role_dictionary = shared

    with organism.evaluation_context():
        pass

    assert organism.content_form_role_dictionary is \
        organism.core_organism.role_filler_binder.role_dictionary


def test_language_branch_restore_invalidates_existing_scco_observer():
    core = tiny_core()
    session = ShadowSession(core)
    snapshot = core.export_language_dynamic_state(include_synapse_matrices=False)
    original_epoch = core.external_scco_epoch

    core.load_language_dynamic_state(snapshot)
    session.check_owner(core)

    assert core.external_scco_epoch == original_epoch + 1
    assert not session.enabled
    assert session.error == "host runtime restored; create a fresh session"


def test_mesh_decoder_checkpoint_requires_vocabulary_projector_bijection():
    loop = tiny_core().spiking_language
    loop.ensure_tokens([11, 22])
    state = loop.export_state_dict()
    loop.validate_state_dict(state)

    bad = dict(state)
    bad["token_ids"] = list(state["token_ids"])
    bad["token_to_col"] = {11: 0, 22: 0}
    with pytest.raises(ValueError, match="not a bijection"):
        loop.validate_state_dict(bad)

    bad = dict(state)
    bad["w_projector"] = torch.zeros(loop.d_features, 3)
    with pytest.raises(ValueError, match="does not match decoder width"):
        loop.validate_state_dict(bad)


def test_mesh_decoder_checkpoint_rejects_nonfinite_parameters():
    loop = tiny_core().spiking_language
    loop.ensure_tokens([11])
    state = dict(loop.export_state_dict())
    state["w_projector"] = state["w_projector"].clone()
    state["w_projector"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite w_projector"):
        loop.validate_state_dict(state)


def test_checkpoint_validator_checks_authoritative_runtime_readout():
    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "tokenizer_sha256": "0" * 64,
        "col_to_tok": [7, 9],
        "tok_to_col": {7: 0, 9: 1},
        "w_dend_out": torch.zeros(4, 2),
        "pos_phase_vecs": torch.zeros(2, 4),
        "w_basal_branch": torch.zeros(4, 4),
        "w_apical_branch": torch.zeros(4, 4),
        "vsa_encoder_state": {"micro_weights": torch.zeros(1),
                              "base_active_bins": torch.zeros(1),
                              "w_proj": torch.zeros(1)},
        "moe_cortex_state": {},
        "son_motor_state": {},
        "chemistry_state": {},
        "core_runtime_state": {
            "core": {
                "dendritic_plateau_readout": {
                    "attributes": {
                        "col_to_tok": [9, 7],
                        "tok_to_col": {9: 0, 7: 1},
                        "w_dend_out": torch.zeros(4, 2),
                    }
                }
            }
        },
    }
    with pytest.raises(ValueError, match="vocabularies disagree"):
        validate_self_contained_checkpoint(payload)


def test_checkpoint_saving_is_rejected_inside_evaluation():
    core = tiny_core()
    low_level_path = Path(__file__).resolve().parent / "_i29_core_guard_should_not_exist.pt"
    candidate_path = Path(__file__).resolve().parent / "_i29_candidate_guard_should_not_exist.pt"
    assert not low_level_path.exists()
    assert not candidate_path.exists()
    with core.evaluation_context():
        with pytest.raises(RuntimeError, match="forbidden during evaluation"):
            core.save_self_contained_checkpoint(low_level_path)
    assert not low_level_path.exists()

    organism = build_flat(integrated=True)
    with organism.core_organism.evaluation_context():
        with pytest.raises(RuntimeError, match="forbidden during evaluation"):
            organism.save_candidate(candidate_path)
    with organism.evaluation_context():
        with pytest.raises(RuntimeError, match="forbidden during evaluation"):
            organism.save_candidate(candidate_path)
    assert not candidate_path.exists()
