import torch

from ziwago.cortex.moe_cortex import CorticalSynapticMesh


def test_recurrent_telemetry_separates_identity_and_graph_contributions():
    mesh = CorticalSynapticMesh(
        n_zones=1,
        n_population=4,
        seed=3,
        connections_per_source=1,
        collect_telemetry=True,
    )
    mesh.zone_targets.copy_(torch.arange(4).view(1, 4, 1))
    mesh.zone_connection_weights.fill_(1.0)
    mesh.recurrent_targets.copy_(torch.roll(torch.arange(4), shifts=1).view(4, 1))
    mesh.recurrent_connection_weights.fill_(1.0)
    zone_weights = torch.ones(1)

    first = mesh.integrate(
        torch.ones(1, 1, 4), zone_weights, chemistry=None, tick_id=0)
    assert first.telemetry["recurrent_branch_selected_fraction"] == 0.0
    assert first.telemetry["zonal_winner_overrides_recurrence_fraction"] == 1.0

    second = mesh.integrate(
        torch.zeros(1, 1, 4), zone_weights, chemistry=None, tick_id=1)
    telemetry = second.telemetry
    assert telemetry["recurrent_branch_selected_fraction"] == 1.0
    assert telemetry["zonal_winner_overrides_recurrence_fraction"] == 0.0
    assert telemetry["recurrent_identity_component_norm"] > 0.0
    assert telemetry["recurrent_graph_component_norm"] > 0.0
    assert telemetry["recurrent_graph_norm_when_selected"] > 0.0
    assert abs(telemetry["recurrent_graph_l2_fraction"] - 0.15) < 1e-6
