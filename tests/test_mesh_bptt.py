"""Small bounded native Mesh BPTT tests; no full-organism or checkpoint claim."""
from __future__ import annotations

from copy import deepcopy
import pytest
import torch

from ziwago.cortex.moe_cortex import CorticalSynapticMesh
from ziwago.cortex.mesh_bptt import (
    MaskedMeshBPTT, create_candidate, install_candidate, masked_rows, mesh_binding,
    recurrent_rollout, REFINEMENT_MODE, WEIGHT_FIELDS, validate_candidate,
)
from tools.experiment_mesh_bptt import lessons, model_inputs, native_rollout, native_tick, compare_native


def mesh():
    owner = CorticalSynapticMesh(3, 10, seed=7, connections_per_source=3)
    owner.zone_connection_weights[1, 0, 0] = 0
    owner.zone_connection_weights[1, 0] /= owner.zone_connection_weights[1, 0].sum()
    owner.recurrent_connection_weights[0].zero_()
    return owner


def data():
    return lessons(8, 3, 5, 3, 10)


def test_masked_softmax_preserves_structural_holes_and_empty_rows_with_finite_gradient():
    logits = torch.tensor([[0.2, 1.0, -0.5], [1., 0., -1.]], requires_grad=True)
    mask = torch.tensor([[True, False, True], [False, False, False]])
    weights = masked_rows(logits, mask)
    assert torch.equal(weights > 0, mask)
    torch.testing.assert_close(weights.sum(-1), torch.tensor([1., 0.]))
    weights[0, 0].backward()
    assert torch.isfinite(logits.grad).all()
    assert not logits.grad[~mask].any()
    assert logits.grad[mask].abs().sum() > 0


def test_native_replay_matches_independent_chemistry_and_initial_states():
    owner = mesh()
    d = data()
    before = mesh_binding(owner)
    report = compare_native(owner, d, tuple(getattr(owner, name) for name in WEIGHT_FIELDS))
    assert report["source_mismatches"] == 0
    assert report["max_activity_abs_error"] < 3e-6
    assert mesh_binding(owner) == before
    assert owner.last_tick_id == -1


def test_late_only_loss_reaches_existing_recurrent_and_zonal_edges():
    owner = mesh()
    d = data()
    model = MaskedMeshBPTT(owner)
    predicted, _ = model(*model_inputs(d))
    # No final external source events: credit must reach earlier positions
    # through the recurrent graph and its retained population state.
    assert not d["spikes"][:, -1].any()
    loss = predicted[:, -1].square().sum()
    loss.backward()
    for grad, support in ((model.zone_logits.grad, model.zone_support),
                          (model.recurrent_logits.grad, model.recurrent_support)):
        assert grad is not None and torch.isfinite(grad).all()
        assert grad[support].abs().sum() > 0
        assert not grad[~support].any()


def test_recurrent_gradient_matches_finite_difference_on_stable_native_branch():
    owner = mesh()
    d = data()
    model = MaskedMeshBPTT(owner)
    actual, sources = model(*model_inputs(d))
    # Fixed endpoint functional; pick largest nonzero coordinate for a
    # meaningful numerical check, report no claim at max/clamp ties.
    loss = actual[:, -1].square().sum()
    loss.backward()
    grad = model.recurrent_logits.grad.detach()
    index = tuple(torch.unravel_index(grad.abs().argmax(), grad.shape))
    expected = float(grad[index])
    assert abs(expected) > 1e-5
    eps = 2e-3
    with torch.no_grad():
        original = model.recurrent_logits[index].item()
        model.recurrent_logits[index] = original + eps
        plus, src_plus = model(*model_inputs(d))
        model.recurrent_logits[index] = original - eps
        minus, src_minus = model(*model_inputs(d))
        model.recurrent_logits[index] = original
        numeric = float((plus[:, -1].square().sum() - minus[:, -1].square().sum()) / (2 * eps))
    assert torch.equal(src_plus, sources) and torch.equal(src_minus, sources)
    assert numeric == pytest.approx(expected, rel=0.05, abs=1e-5)


def candidate_for(owner):
    model = MaskedMeshBPTT(owner)
    with torch.no_grad():
        model.zone_logits[0, 1, 0] += 1
        model.recurrent_logits[1, 0] -= 0.7
    return model.candidate()


def test_candidate_rejects_stale_binding_hash_tamper_and_wrong_rule_without_mutation():
    owner = mesh()
    candidate = candidate_for(owner)
    before = mesh_binding(owner)
    with pytest.raises(ValueError, match="requires"):
        install_candidate(owner, candidate, expected_tick=-1, live_refinement_mode="same_rule_local")
    with pytest.raises(ValueError, match="stale"):
        install_candidate(owner, candidate, expected_tick=1, live_refinement_mode=REFINEMENT_MODE)
    tampered = deepcopy(candidate)
    tampered["payload"]["zone_connection_weights"][0, 0, 0] += 0.01
    with pytest.raises(ValueError, match="digest"):
        install_candidate(owner, tampered, expected_tick=-1, live_refinement_mode=REFINEMENT_MODE)
    assert mesh_binding(owner) == before
    # Modify a coordinate without altering shape: same receiver binding is
    # essential, not a purported cross-seed universal transfer.
    changed = deepcopy(owner)
    changed.zone_targets[0, 0] = changed.zone_targets[0, 0].roll(1)
    before_changed = mesh_binding(changed)
    with pytest.raises(ValueError, match="changed"):
        install_candidate(changed, candidate, expected_tick=-1, live_refinement_mode=REFINEMENT_MODE)
    assert mesh_binding(changed) == before_changed


def test_candidate_cannot_create_edge_even_with_recomputed_integrity():
    owner = mesh()
    zw = owner.zone_connection_weights.clone()
    zw[1, 0] = torch.tensor([.1, .45, .45])
    candidate = create_candidate(mesh_binding(owner), zw, owner.recurrent_connection_weights)
    before = mesh_binding(owner)
    with pytest.raises(ValueError, match="create or prune"):
        validate_candidate(owner, candidate)
    assert mesh_binding(owner) == before


def test_same_native_mesh_owner_install_preserves_ephemera_and_next_tick():
    owner = mesh()
    candidate = candidate_for(owner)
    d = data()
    owner.population_state = d["initial_state"][:1].clone()
    native_tick(owner, d, 0, 0, 1)
    state = {name: getattr(owner, name).clone() for name in
             ("population_state", "eligibility", "recurrent_eligibility")}
    ids = {name: id(getattr(owner, name)) for name in WEIGHT_FIELDS}
    receipt = install_candidate(owner, candidate, expected_tick=1, live_refinement_mode=REFINEMENT_MODE)
    assert receipt["state_preserved"] and owner.last_tick_id == 1
    assert all(torch.equal(value, getattr(owner, name)) for name, value in state.items())
    assert all(id(getattr(owner, name)) == value for name, value in ids.items())
    expected, sources = recurrent_rollout(
        owner.zone_targets, owner.recurrent_targets, owner.zone_connection_weights,
        owner.recurrent_connection_weights, owner.base_retention,
        d["spikes"][:1, 1:2], state["population_state"], d["routing"][:1, 1:2],
        d["chemistry"][:1, 1:2], d["prediction_error"][:1, 1:2], d["global_modulators"][:1, 1:2])
    actual = native_tick(owner, d, 0, 1, 2)
    torch.testing.assert_close(actual.activity, expected[:, 0], atol=3e-6, rtol=2e-5)
    assert torch.equal(actual.final_source, sources[:, 0])
    assert owner.last_tick_id == 2


def test_zonal_only_arm_preserves_exact_recurrent_matrix_and_does_not_train_it():
    owner = mesh()
    model = MaskedMeshBPTT(owner, train_recurrent=False)
    d = data()
    p, _ = model(*model_inputs(d))
    p.square().mean().backward()
    assert model.recurrent_logits.grad is None
    assert torch.equal(model.weights()[1], owner.recurrent_connection_weights)


def test_invalid_nonfinite_controls_fail_before_rollout():
    owner = mesh()
    model = MaskedMeshBPTT(owner)
    d = data()
    d["chemistry"][0, 0, 0, 0] = torch.nan
    with pytest.raises(ValueError, match="finite"):
        model(*model_inputs(d))


def test_real_small_integrated_organism_tick_continues_after_same_owner_mesh_import():
    """Native integrated life/chemistry/cortex path; not just isolated Mesh."""
    from test_v19_spiking_language import tiny_core
    from ziwago.organism.integrated import IntegrationConfig

    torch.set_num_threads(1)
    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig(ticks_per_token=1))
    core.learning_enabled = False
    core.life.learning_enabled = False
    owner = core.moe_cortex.synaptic_mesh
    candidate = candidate_for(owner)
    initial_tick = int(core.chemistry.tick)
    core.life.tick(core, torch.full((64,), .15))
    physical = int(core.chemistry.tick)
    assert physical == initial_tick + 1 == core.moe_cortex.global_clock_tick == owner.last_tick_id
    before_state = owner.population_state.clone()
    before_eligibility = owner.eligibility.clone()
    receipt = install_candidate(owner, candidate, expected_tick=physical,
                                live_refinement_mode=REFINEMENT_MODE)
    assert receipt["state_preserved"] and core.moe_cortex.synaptic_mesh is owner
    assert torch.equal(owner.eligibility, before_eligibility)
    out = core.life.tick(core, torch.full((64,), .35))
    assert int(core.chemistry.tick) == physical + 1 == core.moe_cortex.global_clock_tick
    assert owner.last_tick_id == physical + 1
    frame = out.zone_event_frames[0]
    assert frame.tick_id == physical + 1
    chemistry = frame.chemistry
    assert chemistry is not None and chemistry.tick_id == frame.tick_id
    gs = chemistry.global_state
    controls = torch.tensor([[[gs.get("p_release", 1.), gs.get("ach", .5),
                               gs.get("ne", .3), chemistry.reference_state.get("ne", .3)]]])
    x = frame.spikes_by_zone.transpose(0, 1).unsqueeze(1)
    error = frame.prediction_error_by_zone.reshape(1, 1, -1)
    expected, sources = recurrent_rollout(
        owner.zone_targets, owner.recurrent_targets, owner.zone_connection_weights,
        owner.recurrent_connection_weights, owner.base_retention,
        x, before_state, frame.zone_weights.reshape(1, 1, -1),
        chemistry.zone_state.reshape(1, 1, owner.n_zones, 3).float(), error, controls)
    torch.testing.assert_close(frame.mesh_activity, expected[:, 0], atol=3e-6, rtol=2e-5)
    assert torch.equal(frame.mesh_final_source, sources[:, 0])
