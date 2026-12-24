from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tools.train_knowledge_pack import (
    FEATURE_DIM,
    FEATURE_FORMAT,
    FEATURE_LAYOUT,
    TOPOLOGY,
    VSA_DIM,
    ContractError,
    _capture_rows,
    _parse_role_scene,
    _role_trace_for,
    load_feature_data,
    normalize_projector,
    sha256_file,
)
from ziwago.cognition.language.role_vsa import operator_manifest, operator_sha256
from ziwago.cortex.column import CorticalColumn
from ziwago.cortex.moe_cortex import load_runtime_tree
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.evaluation.gates import _tensor_is_finite_chunked
from ziwago.evaluation.gates import copy_checkpoint_tensor
from ziwago.organism.flat import (
    CheckpointCompatibilityError,
    ZiwagoPureSynapticDialogueOrganismV14,
    _load_checkpoint_payload,
    _release_matching_checkpoint_tensor_owners,
)


def _feature_fixture(base_sha: str) -> dict:
    examples = []
    def add(split, branch, count):
        for i in range(count):
            examples.append({"split": split, "branch": branch,
                             "pair": f"{split}_{branch}_{i}",
                             "prompt": f"prompt {i}", "answer": f"answer {i}",
                             "foil": f"foil {i}", "target_id": i + 1,
                             "foil_id": i + 2})
    add("gate1", None, 2)
    add("train16", "shift_on", 16)
    for branch in ("shift_on", "shift_off", "role_reversed"):
        add("heldout8", branch, 8)
        add("new16", branch, 16)
    add("extra_fact", "shift_on", 1)
    n = len(examples)
    for i, example in enumerate(examples):
        example["target_id"] = i % 100 + 1
        example["foil_id"] = i % 100 + 2
    targets = torch.tensor([row["target_id"] for row in examples]).view(1, n)
    foils = torch.tensor([row["foil_id"] for row in examples]).view(1, n)
    return {
        "format": FEATURE_FORMAT,
        "topology": TOPOLOGY,
        "d_vsa": VSA_DIM,
        "d_features": FEATURE_DIM,
        "feature_layout": FEATURE_LAYOUT,
        "sll_architecture_id": "mesh-coincidence-v1-64x2-history",
        "role_operator_sha256": operator_sha256(),
        "role_vsa_source_sha256": sha256_file(
            Path(__file__).resolve().parents[1] / "ziwago/cognition/language/role_vsa.py"),
        "base_checkpoint_sha256": base_sha,
        "use_ngrams": False,
        "use_manual_domain_bias": False,
        "ca3_write_during_capture": False,
        "capture_learning": False,
        "capture_sleep": False,
        "capture_synapse_policy": {"instances": 48, "eligibility_threshold": 0.15,
                                   "hetero_ltd_suppress_inactive_pre": True,
                                   "global_USSynapseCfg_default_changed": False},
        "role_trace_route": "SLL binding block gated by post-Mesh support; no feature/logit bypass",
        "features": torch.zeros(1, n, FEATURE_DIM),
        "target_ids": targets,
        "foil_ids": foils,
        "examples": examples,
        "zonal_spike_counts": torch.ones(1, n),
        "zonal_spike_opportunities": torch.full((1, n), 100.0),
    }


def test_role_operator_digest_pins_bipolar_k_wta_contract():
    manifest = operator_manifest()
    assert manifest["token_bipolarization"] == "2v_minus_1"
    assert manifest["active_per_block"] == 5
    assert manifest["code_dim"] == 2048
    assert manifest["operator_sha256"] == operator_sha256()
    assert len(manifest["operator_sha256"]) == 64


def test_capture_rows_are_fixed_and_role_parser_tracks_question_slot():
    rows = _capture_rows(Path(__file__).resolve().parents[1])
    counts = {split: sum(row["split"] == split for row in rows)
              for split in ("gate1", "train16", "heldout8", "new16", "extra_fact")}
    assert counts == {"gate1": 2, "train16": 16, "heldout8": 24,
                      "new16": 48, "extra_fact": 1}
    scene, role = _parse_role_scene("Today Alice gave Bob a book. Who received the book?")
    assert scene == {"AGENT": "Alice", "ACTION": "gave", "RECIPIENT": "Bob", "OBJECT": "book"}
    assert role == "RECIPIENT"
    _, reverse_role = _parse_role_scene("Today Alice gave Bob a book. Who gave the book?")
    assert reverse_role == "AGENT"


def test_role_trace_capture_accepts_structured_vsa_shape():
    class FakeEncoder:
        @staticmethod
        def encode_token_id(token_id):
            value = torch.zeros(8, 256)
            for block in range(8):
                start = (int(token_id) + block * 17) % 251
                value[block, start:start + 5] = 1.0
            return value

    class FakeCore:
        vsa_encoder = FakeEncoder()

        @staticmethod
        def encode_text(text):
            return [sum(text.encode("utf-8")) % 50000 + 1]

    trace = _role_trace_for(
        FakeCore(), "Today Alice gave Bob a book. Who received the book?", "shift_on")
    assert tuple(trace.shape) == (8, 256)
    assert int(torch.count_nonzero(trace)) == 40


def test_checkpoint_payload_uses_read_only_mmap_when_supported(tmp_path: Path):
    path = tmp_path / "mmap_fixture.pt"
    expected = torch.arange(64, dtype=torch.float32)
    torch.save({"weights": expected}, path)
    payload, mmap_used = _load_checkpoint_payload(path, mmap=True)
    assert torch.equal(payload["weights"], expected)
    assert mmap_used is True


def test_mmap_readout_banks_are_adopted_and_private_writes_do_not_touch_source(tmp_path: Path):
    path = tmp_path / "readout_banks.pt"
    source = {key: torch.arange(12, dtype=torch.float32).reshape(4, 3).clone()
              for key in ("w_dend_out", "w_core_dend_out", "w_swr_dend_out")}
    torch.save(source, path)
    mapped, used = _load_checkpoint_payload(path, mmap=True)
    assert used is True
    readout = DendriticPlateauMatrixReadout(d_vec=2, d_dend=4, max_pos=3, seed=7)
    readout.load_state_dict({
        "readout_config": {"d_vec": 2, "d_dend": 4, "max_pos": 3},
        "col_to_tok": [1, 2, 3], "tok_to_col": {1: 0, 2: 1, 3: 2},
        **mapped,
    }, adopt_checkpoint_tensors=True)
    assert readout.w_dend_out is mapped["w_dend_out"]
    assert readout.w_core_dend_out is mapped["w_core_dend_out"]
    assert readout.w_swr_dend_out is mapped["w_swr_dend_out"]
    readout.w_dend_out[0, 0] = -123.0
    reopened = torch.load(path, map_location="cpu", weights_only=True)
    assert float(reopened["w_dend_out"][0, 0]) == 0.0


def test_mmap_readout_default_restore_copies_to_owned_buffers(tmp_path: Path):
    path = tmp_path / "mmap_readout_copy.pt"
    source = {key: torch.arange(12, dtype=torch.float32).reshape(4, 3).clone()
              for key in ("w_dend_out", "w_core_dend_out", "w_swr_dend_out")}
    torch.save(source, path)
    mapped, used = _load_checkpoint_payload(path, mmap=True)
    assert used is True
    readout = DendriticPlateauMatrixReadout(d_vec=2, d_dend=4, max_pos=3, seed=7)
    readout.load_state_dict({
        "readout_config": {"d_vec": 2, "d_dend": 4, "max_pos": 3},
        "col_to_tok": [1, 2, 3], "tok_to_col": {1: 0, 2: 1, 3: 2},
        **mapped,
    })
    assert readout.w_dend_out is not mapped["w_dend_out"]
    readout.w_dend_out[0, 0] = -321.0
    assert float(mapped["w_dend_out"][0, 0]) == 0.0


def test_mmap_checkpoint_copy_owns_bytes_without_torch_clone(tmp_path: Path):
    path = tmp_path / "mmap_overlay.pt"
    expected_pos = torch.arange(12, dtype=torch.float32).reshape(6, 2)
    expected_trace = torch.arange(8, dtype=torch.int32).reshape(2, 4)
    torch.save({"pos_phase_vecs": expected_pos, "w_episode_trace": expected_trace}, path)
    mapped, used = _load_checkpoint_payload(path, mmap=True)
    assert used is True
    copied_pos = copy_checkpoint_tensor(mapped["pos_phase_vecs"], dtype=torch.float32)
    copied_trace = copy_checkpoint_tensor(mapped["w_episode_trace"], dtype=torch.int32)
    assert torch.equal(copied_pos, expected_pos)
    assert torch.equal(copied_trace, expected_trace)
    assert copied_pos.data_ptr() != mapped["pos_phase_vecs"].data_ptr()
    readout = DendriticPlateauMatrixReadout(d_vec=2, d_dend=4, max_pos=6, seed=7)
    readout.apply_checkpoint_overlay({
        "readout_config": {"max_pos": 6}, **mapped,
    })
    assert torch.equal(readout.pos_phase_vecs, expected_pos)
    assert readout.pos_phase_vecs.data_ptr() != mapped["pos_phase_vecs"].data_ptr()
    mapped.clear()
    del mapped
    assert torch.equal(readout.pos_phase_vecs, expected_pos)


def test_runtime_tree_checkpoint_tensor_adoption_keeps_source_owner():
    source = torch.arange(24, dtype=torch.float32)
    adopted = load_runtime_tree(None, source, _adopt_checkpoint_tensors=True)
    cloned = load_runtime_tree(None, source, _adopt_checkpoint_tensors=False)
    assert adopted is source
    assert cloned is not source
    assert torch.equal(adopted, cloned)


def test_runtime_tree_mmap_copy_uses_owned_tensor_storage(tmp_path: Path):
    path = tmp_path / "mmap_runtime.pt"
    expected = torch.arange(32, dtype=torch.float32)
    torch.save({"weight": expected}, path)
    mapped, used = _load_checkpoint_payload(path, mmap=True)
    assert used is True
    restored = load_runtime_tree(None, mapped["weight"], _copy_checkpoint_tensors=True)
    assert torch.equal(restored, expected)
    assert restored.data_ptr() != mapped["weight"].data_ptr()


def test_disposable_restore_releases_only_checkpoint_replaced_large_owners():
    owner = SimpleNamespace(large=torch.ones(1024 * 1024), small=torch.ones(8))
    state = {"__object__": "fixture:Owner", "__object_id__": 1,
             "attributes": {"large": torch.zeros(1024 * 1024),
                            "small": torch.zeros(8)}}
    returned = _release_matching_checkpoint_tensor_owners(
        owner, {"runtime_version": 2, "state": state})
    assert returned is owner
    assert owner.large.numel() == 0
    assert owner.small.numel() == 8


def test_readout_overlay_checkpoint_adoption_keeps_tensor_owners():
    readout = DendriticPlateauMatrixReadout(d_vec=2, d_dend=4, max_pos=3, seed=7)
    positions = torch.randn(3, 2)
    apical = torch.randn(4, 2)
    basal = torch.randn(4, 2)
    readout.apply_checkpoint_overlay({
        "readout_config": {"max_pos": 3}, "pos_phase_vecs": positions,
        "w_apical_branch": apical, "w_basal_branch": basal,
    }, adopt_checkpoint_tensors=True)
    assert readout.pos_phase_vecs is positions
    assert readout.w_apical_branch is apical
    assert readout.w_basal_branch is basal


def test_chunked_checkpoint_finite_check_is_equivalent_for_late_nan_and_strides():
    finite = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    assert _tensor_is_finite_chunked(finite, chunk_elements=5)
    late_nan = finite.clone()
    late_nan[-1, -1] = float("nan")
    assert not _tensor_is_finite_chunked(late_nan, chunk_elements=5)
    assert _tensor_is_finite_chunked(finite.t(), chunk_elements=5)


def test_feature_artifact_checks_real_topology_and_all_gate_splits(tmp_path: Path):
    base = tmp_path / "base.pt"
    base.write_bytes(b"pinned base checkpoint bytes")
    data = _feature_fixture(sha256_file(base))
    feature_path = tmp_path / "features.pt"
    torch.save(data, feature_path)
    loaded = load_feature_data(feature_path, sha256_file(base), operator_sha256())
    assert tuple(loaded["features"].shape) == (1, 91, 516)

    data["topology"] = {"columns": 8, "neurons_per_column": 256}
    torch.save(data, feature_path)
    with pytest.raises(ContractError, match="16x1024"):
        load_feature_data(feature_path, sha256_file(base), operator_sha256())


def test_feature_artifact_rejects_stale_role_operators(tmp_path: Path):
    base = tmp_path / "base.pt"
    base.write_bytes(b"pinned base checkpoint bytes")
    data = _feature_fixture(sha256_file(base))
    data["role_operator_sha256"] = "0" * 64
    feature_path = tmp_path / "features.pt"
    torch.save(data, feature_path)
    with pytest.raises(ContractError, match="role operator SHA-256"):
        load_feature_data(feature_path, sha256_file(base), operator_sha256())


def test_live_loader_checks_role_sha_topology_and_instance_policy_before_restore(tmp_path: Path):
    columns = []
    for _ in range(16):
        attrs = {}
        for name in ("w_ff", "w_fb", "w_rec"):
            attrs[name] = {"attributes": {
                "eligibility_threshold": 0.15,
                "hetero_ltd_suppress_inactive_pre": True,
            }}
        columns.append({"attributes": attrs})
    contract = {
        "format": "ziwago.knowledge-pack.v1",
        "topology": {"columns": 16, "neurons_per_column": 1024},
        "d_vsa": 2048,
        "d_features": 516,
        "sll_architecture_id": "mesh-coincidence-v1-64x2-history",
        "role_operator_sha256": operator_sha256(),
        "runtime_constraints": {"use_ngrams": False,
                                 "use_manual_domain_bias": False,
                                 "router_credit_enabled": False},
    }
    payload = {
        "knowledge_pack_contract": contract,
        "spiking_language_state": {
            "architecture_id": contract["sll_architecture_id"],
            "d_features": 516,
            "w_projector": torch.ones(516, 1) / (516 ** 0.5),
            "token_ids": [0],
        },
        "moe_cortex_state": {"state": {"attributes": {"columns": columns}}},
    }
    pack_path = tmp_path / "pack.pt"
    torch.save(payload, pack_path)

    class Loop:
        d_features = 516
        architecture_id = "mesh-coincidence-v1-64x2-history"
        router_credit_enabled = True

    class MoE:
        n_columns = 16
        neurons_per_column = 1024
        use_manual_domain_bias = True

    class FakeCore:
        _evaluation_depth = 0
        spiking_language_loop = Loop()
        moe_cortex = MoE()
        use_ngrams = True
        def load_self_contained_checkpoint(self, *args, **kwargs):
            return {"restored": True}

    fake = FakeCore()
    receipt = ZiwagoPureSynapticDialogueOrganismV14.load_knowledge_pack(fake, pack_path)
    assert receipt["knowledge_pack_loaded"] is True
    assert receipt["synapse_instances_checked"] == 48
    assert fake.use_ngrams is False
    assert fake.moe_cortex.use_manual_domain_bias is False
    assert fake.spiking_language_loop.router_credit_enabled is False

    payload["knowledge_pack_contract"]["role_operator_sha256"] = "0" * 64
    torch.save(payload, pack_path)
    fake = FakeCore()
    with pytest.raises(CheckpointCompatibilityError, match="role-VSA operator SHA-256"):
        ZiwagoPureSynapticDialogueOrganismV14.load_knowledge_pack(fake, pack_path)


def test_projector_normalization_is_columnwise_and_preserves_zero_columns():
    loop = SimpleNamespace(w_projector=torch.tensor([[3.0, 0.0], [4.0, 0.0]]))
    report = normalize_projector(loop)
    assert torch.allclose(loop.w_projector[:, 0], torch.tensor([0.6, 0.8]))
    assert torch.equal(loop.w_projector[:, 1], torch.zeros(2))
    assert report["nonzero_columns"] == 1
    assert report["norm_min"] == pytest.approx(1.0)


def test_native_sll_batch_receives_516d_and_learns_only_projector():
    moe = SimpleNamespace(n_columns=16, neurons_per_column=1024)
    loop = SpikingLanguageLoop(moe, seed=7)
    loop.set_token_code_provider(lambda token_id: torch.nn.functional.one_hot(
        torch.tensor(token_id % VSA_DIM), num_classes=VSA_DIM).float())
    features = torch.zeros(1, 2, FEATURE_DIM)
    features[0, 0, 128] = 1.0
    features[0, 1, 129] = 1.0
    receipt = loop.learn_batch(features, torch.tensor([[11, 12]]), token_ids=[])
    assert receipt["positions"] == 2
    assert receipt["updated"] == 2
    assert loop.w_projector.shape == (FEATURE_DIM, 2)
    normalize_projector(loop)
    assert torch.allclose(loop.w_projector.norm(dim=0), torch.ones(2), atol=1e-5)


def test_sll_projector_freeze_prevents_batch_weight_updates():
    moe = SimpleNamespace(n_columns=16, neurons_per_column=1024)
    loop = SpikingLanguageLoop(moe, seed=8)
    loop.set_token_code_provider(lambda token_id: torch.nn.functional.one_hot(
        torch.tensor(token_id % VSA_DIM), num_classes=VSA_DIM).float())
    loop.ensure_tokens([11])
    before = loop.w_projector.clone()
    loop.projector_updates_enabled = False
    receipt = loop.learn_batch(torch.ones(1, 1, FEATURE_DIM), torch.tensor([[11]]))
    assert receipt["updated"] == 0
    assert torch.equal(loop.w_projector, before)


def _fake_warmup_core():
    class Synapse:
        learning_enabled = True

    class Column:
        def __init__(self):
            self.w_ff, self.w_fb, self.w_rec = Synapse(), Synapse(), Synapse()
            self.freeze_internal_warmup = False

    loop = SimpleNamespace(representation_updates_enabled=True,
                           mesh_synapse_updates_enabled=False,
                           projector_updates_enabled=True,
                           freeze_vocab_growth=False,
                           router_credit_enabled=True)
    return SimpleNamespace(_evaluation_depth=0, _knowledge_pack_warmup_active=False,
                           spiking_language_loop=loop,
                           moe_cortex=SimpleNamespace(columns=[Column(), Column()]))


def test_warmup_switches_only_declared_receivers_and_restores_after_error():
    core = _fake_warmup_core()
    with pytest.raises(RuntimeError, match="fixture"):
        with ZiwagoPureSynapticDialogueOrganismV14.freeze_internal_warmup(core) as report:
            assert core.spiking_language_loop.representation_updates_enabled is False
            assert core.spiking_language_loop.mesh_synapse_updates_enabled is True
            assert core.spiking_language_loop.projector_updates_enabled is False
            assert core.spiking_language_loop.router_credit_enabled is False
            assert all(not c.w_ff.learning_enabled for c in core.moe_cortex.columns)
            assert report["allowed_learning_receivers"] == [
                "synaptic_mesh", "dendrite.w_apical_gate"]
            raise RuntimeError("fixture")
    assert core.spiking_language_loop.representation_updates_enabled is True
    assert core.spiking_language_loop.mesh_synapse_updates_enabled is False
    assert core.spiking_language_loop.projector_updates_enabled is True
    assert core.spiking_language_loop.router_credit_enabled is True
    assert all(c.w_ff.learning_enabled and not c.freeze_internal_warmup
               for c in core.moe_cortex.columns)


def test_column_warmup_keeps_apical_error_but_skips_local_plasticity():
    class Pyr:
        def __init__(self):
            self.v_a = torch.zeros(1, 2)
            self.apical_error = None

    class Dendrite:
        called = False
        def learn(self, *args, **kwargs):
            self.called = True

    col = object.__new__(CorticalColumn)
    col._mod_ctx = {}
    col._last_transition_available = True
    col._last_x_ff = torch.zeros(1, 2)
    trace_tensor = torch.zeros(1, 2)
    col._trace_ring = [(trace_tensor, trace_tensor, trace_tensor, trace_tensor,
                        trace_tensor, trace_tensor, trace_tensor, 1.0)]
    col._trace_ring_ptr = 1
    col._trace_ring_tick_id = [9]
    col.ticks_per_token = 1
    col._last_sst_gate = 1.0
    col.pyr = Pyr()
    col.sst = torch.ones(1)
    col.w_sst_in = torch.ones(1, 2)
    col.dendrite = Dendrite()
    col.freeze_internal_warmup = True
    out = CorticalColumn.inject_apical_error(col, torch.ones(2), tick_id=9)
    assert torch.equal(out, torch.full((1, 2), 0.5))
    assert torch.equal(col.pyr.v_a, torch.full((1, 2), 3.0))
    assert torch.equal(col.w_sst_in, torch.ones(1, 2))
    assert col.dendrite.called is False

