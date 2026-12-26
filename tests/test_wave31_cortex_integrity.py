"""Small CPU witnesses for Wave31 physical ownership and credit boundaries."""
import pytest
import torch

from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.moe_cortex import (
    BlockSparse32x32Connector, CorticalSynapticMesh, MeshChemicalSnapshot,
    SparselyGatedCorticalMoE, ReferenceInvariantLagPLVRouter,
    DiscretePredictiveCodingBarrier, export_runtime_tree,
)
from ziwago.organism.trainer_handoff import data_sha256


def digest(owner):
    return data_sha256(export_runtime_tree(owner))


@pytest.mark.parametrize("mutate", ["tensor", "numpy"])
def test_branch_kernel_public_alias_cannot_mutate_another_owner(mutate):
    a, b = [GenesisSynapse(7, 2, USSynapseCfg()) for _ in range(2)]
    x = torch.zeros(1, 7)
    x[0, 0] = 1.
    initial = b._cooperative_drive(x).clone()
    state = digest(b)
    snapshot = a.branch_kernel
    assert snapshot is b.branch_kernel
    geometry = data_sha256(snapshot)
    if mutate == "tensor":
        snapshot[0, -1] = .9
    else:
        snapshot.numpy()[0, -1] = .9
    assert data_sha256(snapshot) != geometry
    assert torch.equal(b._cooperative_drive(x), initial)
    assert digest(b) == state
    assert data_sha256(b.branch_kernel) == geometry
    assert a.branch_kernel is b.branch_kernel
    with pytest.raises(ValueError, match="shared kernel"):
        a.branch_kernel = snapshot


def test_connector_batch_credit_does_not_invent_coincidences():
    conn = BlockSparse32x32Connector(32, 32, active_blocks_per_row=1)
    conn.block_weights.fill_(.25)
    pre = torch.stack((torch.ones(32), torch.zeros(32)))
    post = torch.stack((torch.zeros(32), torch.ones(32)))
    conn.local_stdp_step(pre, post, f_mod=1., lr=1.)
    assert torch.allclose(conn.block_weights, torch.full_like(conn.block_weights, .22))


def test_connector_wide_fanout_has_valid_offsets():
    conn = BlockSparse32x32Connector(192, 192, active_blocks_per_row=6)
    assert conn.block_weights.numel() == 6 * 6 * 32 * 32


@pytest.mark.parametrize("bad", ["clock", "spikes", "weights", "chemistry", "prediction"])
def test_rejected_mesh_tick_does_not_mutate_owner(bad):
    mesh = CorticalSynapticMesh(2, 8)
    spikes, weights, zone_state = torch.ones(2, 2, 8), torch.ones(2), torch.ones(2, 3)
    prediction = torch.zeros(2)
    if bad == "spikes":
        spikes[0, 0, 0] = float("nan")
    elif bad == "weights":
        weights[0] = float("inf")
    elif bad == "chemistry":
        zone_state[0, 0] = float("nan")
    elif bad == "prediction":
        prediction[0] = float("nan")
    snapshot = MeshChemicalSnapshot(2 if bad == "clock" else 1, "wake", {}, zone_state)
    before = digest(mesh)
    with pytest.raises(ValueError):
        mesh.integrate(spikes, weights, snapshot, tick_id=1,
                       prediction_error_by_zone=prediction)
    assert digest(mesh) == before


def test_mesh_rejects_nonfinite_credit_before_update():
    mesh = CorticalSynapticMesh(2, 8)
    mesh.eligibility.fill_(1.)
    mesh.recurrent_eligibility.fill_(1.)
    before = digest(mesh)
    with pytest.raises(ValueError, match="finite"):
        mesh.learn(torch.full((8,), float("nan")))
    assert digest(mesh) == before


def test_mesh_sws_invalid_threshold_is_atomic_and_vacancy_has_no_trace():
    mesh = CorticalSynapticMesh(2, 8)
    before = digest(mesh)
    with pytest.raises(ValueError, match="finite"):
        mesh.consolidate_sws(relative_prune_threshold=float("nan"))
    assert digest(mesh) == before
    mesh.zone_connection_weights[0, 0].zero_()
    mesh.eligibility[0, 0].fill_(1.)
    mesh.consolidate_sws()
    assert torch.count_nonzero(mesh.eligibility[0, 0]) == 0
    assert torch.count_nonzero(mesh.zone_connection_weights[0, 0]) == 0


def test_router_manual_domains_work_on_small_topologies():
    moe = SparselyGatedCorticalMoE(2, 32, 8)
    for domain in ("wiki", "dialog", "story"):
        ids, weights = moe.route_top_k_columns(torch.ones(8), domain_tag=domain)
        assert sorted(ids) == [0, 1]
        assert torch.allclose(weights.sum(), torch.tensor(1.))


def test_lag_router_does_not_lose_small_phase_at_large_common_offset():
    a, b = ReferenceInvariantLagPLVRouter(4), ReferenceInvariantLagPLVRouter(4)
    for _ in range(20):
        rates = torch.tensor([.02, .08, .14, .18])
        assert torch.equal(a.step_phases_and_compute_causal_matrix(rates, 0.),
                           b.step_phases_and_compute_causal_matrix(rates, 1e8))
    assert digest(a) == digest(b)
    before = digest(a)
    with pytest.raises(ValueError, match="finite"):
        a.step_phases_and_compute_causal_matrix(rates, float("nan"))
    assert digest(a) == before
    with pytest.raises(ValueError, match="finite"):
        a.step_phases_and_compute_causal_matrix(torch.full((4,), 3e38))
    assert digest(a) == before


def test_discrete_barrier_nonfinite_evidence_is_not_a_valid_match():
    barrier = DiscretePredictiveCodingBarrier()
    before = digest(barrier)
    with pytest.raises(ValueError, match="finite"):
        barrier.evaluate_discrete_pin_and_stranger_check(float("nan"), .7, .1)
    assert digest(barrier) == before
