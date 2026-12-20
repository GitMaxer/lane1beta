from __future__ import annotations

import torch

from ziwago.cortex.moe_cortex import CorticalSynapticMesh


def test_mesh_eligibility_follows_final_competition_and_edge_strength():
    zonal = CorticalSynapticMesh(1, 4, seed=3, connections_per_source=2)
    zonal.zone_targets[0, 0] = torch.tensor([1, 2])
    zonal.zone_connection_weights.zero_()
    zonal.zone_connection_weights[0, 0] = torch.tensor([0.25, 0.75])
    spikes = torch.zeros(1, 1, 4)
    spikes[0, 0, 0] = 1.0

    result = zonal.integrate(spikes, torch.ones(1), None, tick_id=1,
                             capture_eligibility=True)

    assert result.final_source[0, 1].item() == 0
    assert result.final_source[0, 2].item() == 0
    torch.testing.assert_close(
        result.zonal_eligibility[0, 0], torch.tensor([0.25, 0.75]))

    # A recurrently selected output retains its zonal proposal separately,
    # while only the final recurrent branch receives recurrent eligibility.
    recurrent = CorticalSynapticMesh(1, 4, seed=5, connections_per_source=1)
    recurrent.zone_targets[0, 0, 0] = 1
    recurrent.zone_connection_weights.zero_()
    recurrent.zone_connection_weights[0, 0, 0] = 1.0
    recurrent.recurrent_targets.zero_()
    recurrent.recurrent_targets[1, 0] = 1
    recurrent.recurrent_connection_weights.zero_()
    recurrent.recurrent_connection_weights[1, 0] = 1.0
    recurrent.population_state = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
    weak_zonal = torch.zeros(1, 1, 4)
    weak_zonal[0, 0, 0] = 0.1

    result = recurrent.integrate(weak_zonal, torch.ones(1), None, tick_id=1,
                                 capture_eligibility=True)

    assert result.winner_zone[0, 1].item() == 0  # best zonal proposal
    assert result.final_source[0, 1].item() == -2  # recurrence won final selection
    assert result.zonal_eligibility[0, 0, 0].item() == 0.0
    assert result.recurrent_eligibility[1, 0].item() > 0.0


def test_awake_mesh_learning_preserves_pruned_edges_and_zero_rows():
    mesh = CorticalSynapticMesh(1, 3, seed=7, connections_per_source=2)
    mesh.zone_targets[0, 0] = torch.tensor([1, 2])
    mesh.zone_connection_weights.zero_()
    mesh.zone_connection_weights[0, 0, 0] = 1.0
    mesh.eligibility[0, 0] = torch.tensor([0.0, 1.0])
    mesh.zone_targets[0, 1] = torch.tensor([0, 2])
    mesh.zone_connection_weights[0, 1].zero_()
    mesh.eligibility[0, 1] = 1.0
    mesh.recurrent_connection_weights.zero_()
    mesh.recurrent_eligibility.zero_()

    mesh.learn(torch.tensor([0.0, 0.0, 1.0]))

    assert mesh.zone_connection_weights[0, 0, 1].item() == 0.0
    torch.testing.assert_close(mesh.zone_connection_weights[0, 1], torch.zeros(2))


def test_mesh_update_norm_reports_applied_change_after_row_normalization():
    mesh = CorticalSynapticMesh(1, 3, seed=11, connections_per_source=2)
    mesh.zone_targets[0, 0] = torch.tensor([1, 2])
    mesh.zone_connection_weights.zero_()
    mesh.zone_connection_weights[0, 0] = torch.tensor([0.5, 0.5])
    mesh.eligibility.zero_()
    mesh.eligibility[0, 0] = 1.0
    mesh.recurrent_connection_weights.zero_()
    mesh.recurrent_eligibility.zero_()
    before = mesh.zone_connection_weights.clone()

    reported = mesh.learn(torch.tensor([0.0, 1.0, 1.0]))

    actual = float((mesh.zone_connection_weights - before).norm())
    assert reported == actual == 0.0
    assert mesh.last_update_norm == 0.0
