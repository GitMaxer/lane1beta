"""Parity checks for lane-batched sparse mesh recurrence."""

import torch

from tools.scalable_mesh import recurrent
from ziwago.cortex.moe_cortex import CorticalSynapticMesh, MeshChemicalSnapshot


def _mesh(seed):
    # Small real mesh; lane state is independent while topology is shared.
    mesh = CorticalSynapticMesh(n_zones=2, n_population=32, seed=seed)
    return mesh


def test_batched_recurrence_matches_independent_real_meshes():
    meshes = [_mesh(91), _mesh(91)]
    a = meshes[0]
    g = torch.Generator().manual_seed(700)
    batch, ticks, zones, cells = 2, 4, 2, 32
    spikes = torch.rand(batch, ticks, zones, cells, generator=g).gt(.91).float()
    weights = torch.tensor([[.3, .7], [.8, .2]])
    states = torch.rand(batch, cells, generator=g)
    states[0] *= .2
    states[1] = .4 + states[1] * .5
    ez = torch.rand(batch, *a.eligibility.shape, generator=g) * .2
    er = torch.rand(batch, *a.recurrent_eligibility.shape, generator=g) * .2
    initial_states, initial_ez, initial_er = states.clone(), ez.clone(), er.clone()
    error = torch.tensor([[.1, .9], [.8, .2], [.4, .7], [.9, .1]])
    zones_state = torch.tensor([
        [[[.9, .1, .2], [.5, .6, .8]], [[.6, .5, .4], [.95, .05, .1]]],
        [[[.4, .7, .9], [.8, .2, .3]], [[.7, .3, .5], [.55, .8, .7]]],
        [[[.95, .02, .1], [.45, .6, .6]], [[.5, .5, .2], [.9, .1, .4]]],
        [[[.6, .4, .8], [.7, .3, .3]], [[.8, .1, .2], [.4, .9, .9]]],
    ])
    global_values = [
        dict(p_release=.25, ach=.2, ne=.1, da_phasic=.3, nmda_gain=.8),
        dict(p_release=.9, ach=1.6, ne=.8, da_phasic=.7, nmda_gain=1.2),
        dict(p_release=.5, ach=.7, ne=.3, da_phasic=.2, nmda_gain=.9),
        dict(p_release=1.2, ach=1.9, ne=.9, da_phasic=.8, nmda_gain=1.4),
    ]
    activities, sources = [], []
    for t in range(ticks):
        acts, srcs = [], []
        for lane, mesh in enumerate(meshes):
            chem = MeshChemicalSnapshot(
                tick_id=t + 1, phase="awake", global_state=global_values[(t+lane)%ticks],
                zone_state=zones_state[t, lane], reference_state={"ne": .3})
            mesh.population_state = states[lane:lane+1].clone()
            mesh.eligibility = ez[lane].clone()
            mesh.recurrent_eligibility = er[lane].clone()
            result = mesh.integrate(
                spikes[lane, t].unsqueeze(1), weights[lane], chem, t + 1,
                capture_eligibility=True,
                prediction_error_by_zone=error[t])
            acts.append(result.activity.squeeze(0))
            srcs.append(result.final_source.squeeze(0))
            states[lane] = mesh.population_state[0]
            ez[lane] = mesh.eligibility
            er[lane] = mesh.recurrent_eligibility
        activities.append(torch.stack(acts))
        sources.append(torch.stack(srcs))

    topology = {k: getattr(a, k).clone() for k in (
        "zone_targets", "zone_connection_weights", "recurrent_targets",
        "recurrent_connection_weights")}
    topology["base_retention"] = a.base_retention
    # Direct recurrent parity is checked against the real integrate observations above.
    zone = zones_state.transpose(0, 1).contiguous()
    global_mod = torch.tensor([[[v["p_release"], v["ach"], v["ne"], .3]
                                for v in global_values[i:]+global_values[:i]]
                               for i in range(batch)],dtype=torch.float64)
    act, src, final_ez, final_er = recurrent(
        topology, spikes, initial_states, initial_ez, initial_er,
        weights[:,None,:].expand(-1,ticks,-1), zone,
        error.unsqueeze(0).expand(batch, -1, -1), global_mod)
    torch.testing.assert_close(act, torch.stack(activities, dim=1), rtol=2e-5, atol=2e-6)
    assert torch.equal(src, torch.stack(sources, dim=1))
    torch.testing.assert_close(final_ez, ez)
    torch.testing.assert_close(final_er, er)
