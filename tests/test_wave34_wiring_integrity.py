"""Wave34 CPU witnesses: exact Mesh geometry and delayed physical ownership."""
import pytest
import torch

from ziwago.cortex.moe_cortex import (
    CorticalSynapticMesh, MeshChemicalSnapshot, MeshPlasticitySample,
    ReferenceInvariantLagPLVRouter, _sample_mesh_targets, export_runtime_tree,
)
from ziwago.organism.trainer_handoff import data_sha256


def digest(owner):
    return data_sha256(export_runtime_tree(owner))


@pytest.mark.parametrize("zones,pop,fanout,seed", [
    (1, 1, 1, 0), (2, 7, 4, 1), (3, 31, 4, 33),
    (2, 129, 5, 6), (3, 257, 1, 17), (16, 1024, 4, 23),
])
def test_streamed_native_mesh_geometry_exact_original_seed(zones, pop, fanout, seed):
    generator = torch.Generator().manual_seed(seed)
    old_zones = torch.rand(zones, pop, pop, generator=generator).topk(fanout, dim=-1).indices
    old_recurrent = torch.rand(pop, pop, generator=generator).topk(fanout, dim=-1).indices
    final_rng = generator.get_state()
    m = CorticalSynapticMesh(zones, pop, connections_per_source=fanout, seed=seed)
    assert torch.equal(m.zone_targets, old_zones)
    assert torch.equal(m.recurrent_targets, old_recurrent)
    generator.manual_seed(seed)
    new_zones = _sample_mesh_targets(zones * pop, pop, fanout, generator)
    new_recurrent = _sample_mesh_targets(pop, pop, fanout, generator)
    assert torch.equal(generator.get_state(), final_rng)
    assert torch.equal(new_zones.reshape_as(old_zones), old_zones)
    assert torch.equal(new_recurrent, old_recurrent)


@pytest.mark.parametrize("tick,chem_tick", [(1.1, 1.9), (True, 1), (1, 1.9), (1, True)])
def test_mesh_tick_rejects_fractional_and_boolean_identity_before_state(tick, chem_tick):
    mesh = CorticalSynapticMesh(2, 8)
    before = digest(mesh)
    snap = MeshChemicalSnapshot(chem_tick, "awake", {}, torch.ones(2, 3))
    with pytest.raises(ValueError, match="tick"):
        mesh.integrate(torch.ones(2, 1, 8), torch.ones(2), snap, tick)
    assert digest(mesh) == before


@pytest.mark.parametrize("tick", [True, 1.2, -1])
def test_plasticity_sample_and_snapshot_need_exact_integer_tick(tick):
    with pytest.raises(ValueError, match="tick"):
        MeshPlasticitySample(tick, .2, 1.)
    snap = MeshChemicalSnapshot(tick, "awake", {"da_phasic": .2}, torch.ones(2, 3))
    with pytest.raises(ValueError, match="tick"):
        snap.plasticity_at(tick)


def test_lag_overflow_hidden_by_final_tanh_rejects_before_ring_write():
    r = ReferenceInvariantLagPLVRouter(4)
    bad = torch.tensor([0., 1e20, 0., 1e20])
    # Original router accepted each finite input and had already stored +Inf
    # transfer on iteration 13, while its returned causal matrix stayed finite.
    rejected = False
    for _ in range(50):
        before = digest(r)
        try:
            r.step_phases_and_compute_causal_matrix(bad)
        except ValueError:
            rejected = True
            assert digest(r) == before
            break
    assert rejected
    assert torch.isfinite(r.directed_transfer_matrix).all()


@pytest.mark.parametrize("delay", [-1, 0, 64, 65])
def test_invalid_delay_cannot_alias_ring_before_owner_mutation(delay):
    r = ReferenceInvariantLagPLVRouter(4)
    r.axonal_delays_ms[0, 1] = delay
    before = digest(r)
    with pytest.raises(ValueError, match="delays"):
        r.step_phases_and_compute_causal_matrix(torch.rand(4))
    assert digest(r) == before


def test_rem_rank_tie_preserves_smallest_target_and_recurrent_reuse():
    m = CorticalSynapticMesh(1, 4, connections_per_source=2, seed=37)
    m.zone_targets[0, 2] = torch.tensor([3, 1])
    m.zone_connection_weights[0, 2] = torch.tensor([.5, .5])
    m.zone_targets[0, 0] = torch.tensor([0, 2])
    m.zone_connection_weights[0, 0] = torch.tensor([1., 0.])
    m.recurrent_targets[0] = torch.tensor([0, 2])
    m.recurrent_connection_weights[0] = torch.tensor([1., 0.])
    old = torch.tensor([1., 0., 0., 0.])
    fresh = torch.tensor([0., 0., 1., 0.])
    status = m.sprout_from_episode_traces({0: old}, {0: fresh}, max_new_edges=2)
    assert status == {"zonal_edges_created": 1, "recurrent_edges_created": 1}
    assert int(m.zone_targets[0, 0, 1]) == 1
    assert int(m.recurrent_targets[0, 1]) == 1
