import torch

from ziwago.cortex.moe_cortex import CorticalSynapticMesh, MeshChemicalSnapshot


def _chemistry(tick_id: int, *, ne: float, n_zones: int = 2):
    return MeshChemicalSnapshot(
        tick_id=tick_id,
        phase="awake",
        global_state={"ne": ne, "ach": 0.5, "p_release": 1.0},
        zone_state=torch.tensor([[1.0, 0.0, 0.0]] * n_zones),
        reference_state={"ne": 0.3},
    )


def _mesh() -> CorticalSynapticMesh:
    mesh = CorticalSynapticMesh(
        n_zones=2, n_population=2, seed=7, connections_per_source=1,
        collect_telemetry=True,
    )
    mesh.zone_targets.copy_(torch.arange(2).view(1, 2, 1).expand(2, 2, 1))
    mesh.zone_connection_weights.fill_(1.0)
    return mesh


def test_ne_gain_is_baseline_centered_and_requires_local_prediction_error():
    mesh = _mesh()
    spikes = torch.ones(2, 1, 2)
    weights = torch.ones(2)

    baseline = mesh.integrate(
        spikes, weights, _chemistry(0, ne=0.3), tick_id=0,
        prediction_error_by_zone=torch.tensor([1.0, 0.5]),
    )
    assert torch.equal(baseline.ne_surprise_gain_by_zone, torch.ones(2))

    elevated = mesh.integrate(
        spikes, weights, _chemistry(1, ne=0.9), tick_id=1,
        prediction_error_by_zone=torch.tensor([1.0, 0.5]),
    )
    assert elevated.ne_surprise_gain_by_zone[0] > 1.0
    assert elevated.ne_surprise_gain_by_zone[1] > 1.0
    assert torch.all(elevated.ne_surprise_gain_by_zone > 0.0)
    assert elevated.telemetry["ne_surprise_gain_max"] == float(
        elevated.ne_surprise_gain_by_zone.max())

    no_error = mesh.integrate(
        spikes, weights, _chemistry(2, ne=0.9), tick_id=2,
        prediction_error_by_zone=torch.zeros(2),
    )
    assert torch.equal(no_error.ne_surprise_gain_by_zone, torch.ones(2))


def test_local_surprise_changes_mesh_competition_without_removing_evidence():
    mesh = _mesh()
    spikes = torch.ones(2, 1, 2)
    # Zone 1 starts with a modest routing advantage; baseline NE preserves it.
    weights = torch.tensor([0.75, 1.0])
    disabled = _mesh().integrate(
        spikes, weights, _chemistry(0, ne=2.0), tick_id=0,
        prediction_error_by_zone=torch.tensor([1.0, 0.0]),
        enable_ne_surprise_gain=False,
    )
    assert torch.all(disabled.ne_surprise_gain_by_zone == 1.0)
    assert torch.all(disabled.winner_zone == 1)

    baseline = mesh.integrate(
        spikes, weights, _chemistry(0, ne=2.0), tick_id=0,
        prediction_error_by_zone=torch.zeros(2),
    )
    assert torch.all(baseline.winner_zone == 1)

    # A high-error event in zone 0 raises only its own Mesh input gain enough
    # to change the winner, while the competing evidence remains present.
    result = mesh.integrate(
        spikes, weights, _chemistry(1, ne=2.0), tick_id=1,
        prediction_error_by_zone=torch.tensor([1.0, 0.0]),
    )

    assert torch.all(result.ne_surprise_gain_by_zone > 0.0)
    assert torch.all(result.winner_zone == 0)
    assert torch.all(result.activity > 0.0)

