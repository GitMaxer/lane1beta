"""Contracts for the 256D tick-preserving mesh-vector decoder boundary."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.cortex.moe_cortex import CorticalSynapticMesh, MeshChemicalSnapshot


class _FakeDendrite:
    def __init__(self):
        self.apical_gate_calls = []

    def learn(self, *args, **kwargs):
        return None

    def learn_apical_gate(self, error, **kwargs):
        self.apical_gate_calls.append((error.detach().clone(), dict(kwargs)))
        return 0.0


class _FakeColumn:
    def __init__(self, n_population):
        self.dendrite = _FakeDendrite()
        self._last_x_ff = torch.zeros(n_population)
        self.pyr = SimpleNamespace(v_a=torch.zeros(1, n_population))
        self.apical_error_calls = []

    def inject_apical_error(self, error, **kwargs):
        self.apical_error_calls.append(error.detach().clone())
        return error


class _FakeMesh:
    def __init__(self, n_zones=1, n_population=32):
        self.last_credit = None
        self.last_learn_kwargs = None
        self.mapper = CorticalSynapticMesh(
            n_zones, n_population, connections_per_source=1, seed=41)

    def project_population_credit_to_zone(self, credit, zone_id):
        return self.mapper.project_population_credit_to_zone(credit, zone_id)

    def learn(self, credit, **kwargs):
        self.last_credit = credit.detach().clone()
        self.last_learn_kwargs = dict(kwargs)
        return float(credit.detach().float().norm())


class _FakeMoE:
    def __init__(self, n_population=32, n_columns=1):
        self.neurons_per_column = n_population
        self.n_columns = n_columns
        self.columns = [_FakeColumn(n_population) for _ in range(n_columns)]
        self.synaptic_mesh = _FakeMesh(n_columns, n_population)


def _out(n_population=32, nmda_gains=None):
    generator = torch.Generator().manual_seed(703)
    patterns = [torch.rand(1, n_population, generator=generator) for _ in range(3)]
    frames = tuple(
        SimpleNamespace(
            tick_id=40 + i,
            mesh_activity=pattern,
            spikes_by_zone=torch.ones(1, 1, n_population),
            mesh_winner_zones=torch.zeros(1, n_population, dtype=torch.long),
            mesh_zonal_eligibility=torch.ones(1, n_population, 1),
            mesh_recurrent_eligibility=torch.ones(n_population, 1),
            chemistry=(None if nmda_gains is None else MeshChemicalSnapshot(
                40 + i, "awake", {"da_phasic": 0.0, "nmda_gain": nmda_gains[i]},
                torch.ones(1, 3))),
        )
        for i, pattern in enumerate(patterns)
    )
    return SimpleNamespace(
        zone_event_frames=frames,
        mesh_activity=patterns[-1],
        active_expert_ids=[0],
        gating_weights=torch.ones(1),
    )


def test_mesh_vector_frame_is_256d_and_preserves_tick_order():
    loop = SpikingLanguageLoop(_FakeMoE(), seed=11)
    features = loop.cortical_features(_out())

    assert loop.mesh_vector_dim == 256
    assert loop.last_mesh_vector_bins.shape == (4, 256)
    assert loop.last_mesh_population_bins.shape == (4, 32)
    assert loop.last_mesh_vector_tick_ids == (40, 41, 42)
    assert features.shape == (516,)
    assert float(features[:512].norm()) == pytest.approx(1.0)
    assert float(features[512:].norm()) > 0.0


def test_local_credit_traverses_both_projections_into_tick_mesh_credit():
    moe = _FakeMoE()
    loop = SpikingLanguageLoop(moe, seed=13, learning_rate=0.2)
    loop.ensure_tokens([101, 102])
    before_mesh_vector = loop.mesh_vector_encoder.clone()
    before_temporal = loop.temporal_encoder.clone()
    before_projector = loop.w_projector.clone()

    result = loop.learn(_out(), target_token=102, token_ids=[101, 102])

    assert result["updated"] is True
    assert result["mesh_vector_encoder_update_norm"] > 0.0
    assert result["temporal_encoder_update_norm"] > 0.0
    assert result["mesh_credit_time_resolved"] is True
    assert moe.synaptic_mesh.last_credit.shape == (3, 32)
    assert torch.isfinite(moe.synaptic_mesh.last_credit).all()
    assert not torch.equal(before_mesh_vector, loop.mesh_vector_encoder)
    assert not torch.equal(before_temporal, loop.temporal_encoder)
    assert not torch.equal(before_projector, loop.w_projector)


def test_eventless_forward_frame_receives_no_temporal_mesh_credit():
    moe = _FakeMoE()
    loop = SpikingLanguageLoop(moe, seed=13, learning_rate=0.2)
    loop.ensure_tokens([101, 102])
    out = _out()
    out.zone_event_frames[1].mesh_winner_zones.fill_(-1)

    result = loop.learn(out, target_token=102, token_ids=[101, 102])

    assert result["updated"] is True
    assert torch.count_nonzero(moe.synaptic_mesh.last_credit[1]) == 0
    assert torch.count_nonzero(moe.synaptic_mesh.last_credit[0]) > 0
    assert torch.count_nonzero(moe.synaptic_mesh.last_credit[2]) > 0


def test_recurrent_only_residue_is_not_promoted_to_a_decoder_spike():
    loop = SpikingLanguageLoop(_FakeMoE(), seed=17)
    loop.ensure_tokens([101, 102])
    out = _out()
    # There is a raw zonal proposal, but recurrence wins every output cell.
    # The tiny continuous residue must not be normalized into a token cue.
    for frame in out.zone_event_frames:
        frame.mesh_final_source = torch.full((1, 32), -2, dtype=torch.long)
        frame.mesh_activity = torch.full((1, 32), 1e-6)
    features = loop.cortical_features(out)

    assert loop.last_raw_spike_norm > 0.0
    assert loop.last_mesh_winner_count == 0
    assert loop.last_spike_nonzero is False
    assert torch.count_nonzero(loop.last_mesh_population_ticks[0]) == 0
    assert torch.count_nonzero(features) == 0


def test_final_zonal_source_keeps_real_mesh_event_when_raw_proposal_is_absent():
    loop = SpikingLanguageLoop(_FakeMoE(), seed=19)
    out = _out()
    for frame in out.zone_event_frames:
        frame.mesh_winner_zones.fill_(-1)
        frame.mesh_final_source = torch.full((1, 32), -2, dtype=torch.long)
    out.zone_event_frames[0].mesh_final_source[:, :5] = 0

    features = loop.cortical_features(out)

    assert loop.last_mesh_winner_count == 5
    assert loop.last_spike_nonzero is True
    assert torch.count_nonzero(features) > 0


def test_recurrent_only_frame_is_excluded_from_local_temporal_credit():
    moe = _FakeMoE()
    loop = SpikingLanguageLoop(moe, seed=23, learning_rate=0.2)
    loop.ensure_tokens([101, 102])
    out = _out()
    out.zone_event_frames[1].mesh_final_source = torch.full((1, 32), -2, dtype=torch.long)

    loop.learn(out, target_token=102, token_ids=[101, 102])

    assert torch.count_nonzero(moe.synaptic_mesh.last_credit[1]) == 0
    assert torch.count_nonzero(moe.synaptic_mesh.last_credit[0]) > 0
    assert torch.count_nonzero(moe.synaptic_mesh.last_credit[2]) > 0


def test_task_modulation_reaches_mesh_and_apical_gate_receiver():
    moe = _FakeMoE()
    loop = SpikingLanguageLoop(moe, seed=13, learning_rate=0.2)
    loop.ensure_tokens([101, 102])

    result = loop.learn(_out(), target_token=102, token_ids=[101, 102],
                        task_modulation=0.35)

    assert result["updated"] is True
    assert moe.synaptic_mesh.last_learn_kwargs["task_modulation"] == pytest.approx(0.35)
    assert len(moe.columns[0].dendrite.apical_gate_calls) == 1
    assert moe.columns[0].dendrite.apical_gate_calls[0][1]["f_mod"] == pytest.approx(0.35)
    assert result["apical_error_norm_by_zone"]["0"] > 0.0


def test_sparse_mesh_credit_transpose_respects_zone_specific_coordinates():
    mesh = CorticalSynapticMesh(2, 4, seed=5, connections_per_source=1)
    mesh.zone_targets[0, :, 0] = torch.tensor([2, 0, 1, 3])
    mesh.zone_targets[1, :, 0] = torch.tensor([0, 1, 3, 0])
    mesh.zone_connection_weights.fill_(1.0)
    credit = torch.tensor([0.0, 0.0, 1.0, 0.0])

    zone_0 = mesh.project_population_credit_to_zone(credit, 0)
    zone_1 = mesh.project_population_credit_to_zone(credit, 1)

    torch.testing.assert_close(zone_0, torch.tensor([1.0, 0.0, 0.0, 0.0]))
    torch.testing.assert_close(zone_1, torch.zeros(4))
    with pytest.raises(ValueError, match="Population credit's final dimension"):
        mesh.project_population_credit_to_zone(torch.zeros(3), 0)


def test_wake_credit_cannot_prune_existing_mesh_connections():
    mesh = CorticalSynapticMesh(
        2, 8, seed=29, connections_per_source=2, learning_rate=1.0)
    zonal_support_before = mesh.zone_connection_weights > 0.0
    recurrent_support_before = mesh.recurrent_connection_weights > 0.0
    credit = torch.full((8,), -1.0)
    mesh.eligibility.fill_(1.0)
    mesh.recurrent_eligibility.fill_(1.0)

    mesh.learn(credit, dopamine=0.5)

    assert torch.equal(mesh.zone_connection_weights > 0.0, zonal_support_before)
    assert torch.equal(mesh.recurrent_connection_weights > 0.0, recurrent_support_before)
    torch.testing.assert_close(
        mesh.zone_connection_weights.sum(dim=-1), torch.ones(2, 8))
    torch.testing.assert_close(
        mesh.recurrent_connection_weights.sum(dim=-1), torch.ones(8))


def test_local_column_teaching_uses_each_zone_transpose_and_keeps_mesh_credit():
    moe = _FakeMoE(n_population=32, n_columns=2)
    mapper = moe.synaptic_mesh.mapper
    mapper.zone_targets[0, :, 0] = torch.arange(32)
    mapper.zone_targets[1, :, 0] = torch.roll(torch.arange(32), shifts=1)
    mapper.zone_connection_weights.fill_(1.0)
    loop = SpikingLanguageLoop(moe, seed=17, learning_rate=0.2)
    loop.ensure_tokens([301, 302])
    out = _out()
    out.active_expert_ids = [0, 1]
    out.gating_weights = torch.tensor([0.75, 0.25])

    result = loop.learn(out, target_token=302, token_ids=[301, 302])

    mesh_credit = moe.synaptic_mesh.last_credit.mean(dim=0).clamp(-1.5, 1.5)
    expected_0 = mapper.project_population_credit_to_zone(mesh_credit, 0) * 0.75
    expected_1 = mapper.project_population_credit_to_zone(mesh_credit, 1) * 0.25
    torch.testing.assert_close(moe.columns[0].apical_error_calls[0], expected_0)
    torch.testing.assert_close(moe.columns[1].apical_error_calls[0], expected_1)
    assert not torch.equal(expected_0, expected_1)
    assert result["apical_error_norm_by_zone"] == {
        "0": pytest.approx(float(expected_0.norm())),
        "1": pytest.approx(float(expected_1.norm())),
    }
    assert moe.synaptic_mesh.last_credit.shape == (3, 32)


def test_tick_aligned_nmda_snapshot_reaches_recurrent_mesh_learning():
    moe = _FakeMoE()
    loop = SpikingLanguageLoop(moe, seed=31, learning_rate=0.2)
    loop.ensure_tokens([201, 202])

    result = loop.learn(
        _out(nmda_gains=[0.5, 1.0, 2.0]),
        target_token=202, token_ids=[201, 202])

    assert result["mesh_recurrent_nmda_gain_mean"] == pytest.approx(7.0 / 6.0)
    assert result["mesh_recurrent_nmda_gain_ticks"] == 3
    samples = moe.synaptic_mesh.last_learn_kwargs["plasticity_by_tick"]
    assert [s.nmda_gain for s in samples] == [0.5, 1.0, 2.0]


def test_mesh_uses_da_of_each_plastic_tick_before_any_weight_mutation():
    from dataclasses import replace

    moe = _FakeMoE()
    loop = SpikingLanguageLoop(moe)
    out = _out(nmda_gains=[0.6, 1.0, 1.8])
    a, b, c = out.zone_event_frames
    a.chemistry.global_state["da_phasic"] = -0.2
    c.chemistry.global_state["da_phasic"] = 0.7
    b.mesh_zonal_eligibility = b.mesh_recurrent_eligibility = None
    wrong_tick = replace(c.chemistry, tick_id=b.tick_id)
    original, c.chemistry = c.chemistry, wrong_tick
    with pytest.raises(ValueError, match="share a tick"):
        loop.learn(out, 1, [1, 2])
    assert loop.total_updates == 0 and not loop.token_ids
    assert moe.synaptic_mesh.last_credit is None

    c.chemistry = original
    result = loop.learn(out, 1, [1, 2], modulators={"da_phasic": 1.9})
    samples = moe.synaptic_mesh.last_learn_kwargs["plasticity_by_tick"]
    assert [(s.tick_id, s.da_phasic, s.nmda_gain) for s in samples] == [
        (40, -0.2, 0.6), (42, 0.7, 1.8)]
    assert result["mesh_da_phasic_sum"] == pytest.approx(0.5)
    assert result["mesh_da_phasic_ticks"] == moe.synaptic_mesh.last_credit.size(0) == 2
    for frame in out.zone_event_frames:
        frame.mesh_zonal_eligibility = frame.mesh_recurrent_eligibility = None
    moe.synaptic_mesh.last_credit = None
    assert loop.learn(out, 1, [1, 2])["mesh_update_norm"] == 0
    assert moe.synaptic_mesh.last_credit is None


def test_mesh_da_receiver_switch_preserves_nmda_and_decoder_on_fixed_events():
    from dataclasses import replace

    loop = SpikingLanguageLoop(_FakeMoE(), seed=39)
    loop.ensure_tokens([7, 8])
    out = _out(nmda_gains=[0.5, 2.0, 1.0])
    for frame, da in zip(out.zone_event_frames, [0.5, -0.25, 0.0]):
        frame.chemistry.global_state["da_phasic"] = da
    scores = loop.predict(out, [7, 8])
    # Opposite credit on the first two ticks distinguishes tick pairing from averaging.
    credit = torch.tensor([[1., -1.], [-1., 1.]])
    for enabled in (True, False):
        samples = []
        for frame in out.zone_event_frames:
            frame.chemistry = replace(frame.chemistry, mesh_phasic_da_enabled=enabled)
            samples.append(frame.chemistry.plasticity_at(frame.tick_id))
        assert torch.equal(loop.predict(out, [7, 8]), scores)
        assert [s.nmda_gain for s in samples] == [0.5, 2.0, 1.0]
        mesh = CorticalSynapticMesh(1, 2, seed=39, connections_per_source=2, learning_rate=0.1)
        for edges in (mesh.zone_connection_weights, mesh.recurrent_connection_weights):
            edges.fill_(0.5)
        mesh.zone_targets.copy_(torch.tensor([[[0, 1], [0, 1]]]))
        mesh.recurrent_targets.copy_(mesh.zone_targets[0])
        mesh.learn(credit, eligibility_by_tick=[torch.ones_like(mesh.zone_connection_weights)] * 2,
                   recurrent_eligibility_by_tick=[torch.ones_like(mesh.recurrent_connection_weights)] * 2,
                   plasticity_by_tick=samples[:2])
        # Row sums stay one. Phasic DA changes only the two local learning terms.
        zonal = [0.5375, 0.4625] if enabled else [0.5, 0.5]
        recurrent = [0.5, 0.5] if enabled else [0.4625, 0.5375]
        torch.testing.assert_close(mesh.zone_connection_weights[0, 0], torch.tensor(zonal))
        torch.testing.assert_close(mesh.recurrent_connection_weights[0], torch.tensor(recurrent))


@pytest.mark.parametrize("keep_frames", [True, False])
def test_clock_owner_detects_loss_of_all_chemical_snapshots(keep_frames):
    moe = _FakeMoE()
    moe.integrated_clock_enabled = True
    loop = SpikingLanguageLoop(moe)
    out = _out()
    if not keep_frames:
        out.zone_event_frames = ()
    with pytest.raises(ValueError, match="Missing"):
        loop.learn(out, 1, [1, 2])
    assert loop.total_updates == 0 and not loop.token_ids


def test_v3_state_contract_rejects_the_old_516_feature_layout_id():
    loop = SpikingLanguageLoop(_FakeMoE())
    state = loop.export_state_dict()
    assert state["architecture_id"] == "mesh-contextual-v3-mesh-vector-256-rate-profile"
    assert state["mesh_vector_encoder"].shape == (32, 256)
    assert state["temporal_encoder"].shape == (256, 128)
    assert state["w_projector"].shape == (516, 0)

    old_state = dict(state)
    old_state["architecture_id"] = "mesh-contextual-v2-rate-profile"
    with pytest.raises(ValueError, match="different language architecture"):
        loop.validate_state_dict(old_state)


def test_branch_snapshot_keeps_mesh_vector_runtime_but_not_shared_weights():
    loop = SpikingLanguageLoop(_FakeMoE(), seed=17)
    loop.cortical_features(_out())

    snapshot = loop.export_dynamic_state_dict()
    paths = {tuple(path) for path in snapshot["paths"]}

    assert ("last_mesh_vector_bins",) in paths
    assert ("last_mesh_vector_tick_ids",) in paths
    assert ("mesh_vector_encoder",) not in paths
    assert ("temporal_encoder",) not in paths
    assert ("w_projector",) not in paths

    loop.last_mesh_vector_bins.zero_()
    loop.last_mesh_vector_tick_ids = ()
    loop.load_dynamic_state_dict(snapshot)

    assert loop.last_mesh_vector_bins.shape == (4, 256)
    assert loop.last_mesh_vector_tick_ids == (40, 41, 42)
    assert float(loop.last_mesh_vector_bins.norm()) > 0.0


def test_episode_id_provenance_survives_the_pre_mesh_context_adapter():
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
    from types import SimpleNamespace

    core = object.__new__(ZiwagoPureSynapticDialogueOrganismV14)
    vectors = {
        7: torch.tensor([1.0, 0.0, 0.0]),
        9: torch.tensor([0.0, 1.0, 0.0]),
    }
    core.get_vec64 = lambda token_id: vectors[int(token_id)]
    core._last_pool_c_meta = {
        "status": "supported",
        "recalled_episode_ids": [31, 44],
        "recall_scores": [0.8, 0.6],
        "mesh_source_episode_ids": [31],
    }

    class _FakeHippo:
        def language_evidence(self, *args, **kwargs):
            return ({7: 1.0, 9: 0.5}, "supported", {
                "recalled_episode_ids": [31, 44],
                "recall_scores": [0.8, 0.6],
                "episode_comparisons": [
                    {"dht_episode_id": 31, "status": "positive", "strength": 0.7},
                    {"dht_episode_id": 44, "status": "nonpositive_similarity", "strength": 0.0},
                ],
            })

    core.life = SimpleNamespace(
        hippo=_FakeHippo(),
        _last_hippo=SimpleNamespace(hippo=SimpleNamespace(vta_da_burst=0.4)),
    )
    core.episodic_token_evidence_enabled = True
    votes, status = core._episodic_language_votes(torch.zeros(3), [])
    assert status == "supported"
    assert votes == pytest.approx({7: 1.2, 9: 0.6})

    cue, provenance = core._episodic_mesh_context(
        torch.zeros(3), votes)

    assert float(cue.norm()) == pytest.approx(1.0)
    assert provenance["recalled_episode_ids"] == [31, 44]
    assert provenance["recall_scores"] == [0.8, 0.6]
    assert provenance["mesh_source_episode_ids"] == [31]
    assert provenance["candidate_token_count"] == 2
    assert provenance["retrieval_status"] == "supported"


def test_mesh_recurrent_owner_is_in_branch_state_while_shared_edges_are_not():
    from ziwago.cortex.moe_cortex import CorticalSynapticMesh, SparselyGatedCorticalMoE

    cortex = object.__new__(SparselyGatedCorticalMoE)
    cortex.synaptic_mesh = CorticalSynapticMesh(n_zones=2, n_population=8, seed=23)
    cortex.inter_column_32x32 = {}
    cortex.columns = []
    cortex.synaptic_mesh.population_state.copy_(torch.arange(8).view(1, 8).float())

    snapshot = cortex.export_dynamic_state_dict(include_synapse_matrices=False)
    paths = {tuple(path) for path in snapshot["paths"]}

    assert ("synaptic_mesh", "population_state") in paths
    assert ("synaptic_mesh", "last_tick_id") in paths
    assert ("synaptic_mesh", "zone_connection_weights") not in paths
    assert ("synaptic_mesh", "recurrent_connection_weights") not in paths

    cortex.synaptic_mesh.population_state.zero_()
    cortex.load_dynamic_state_dict(snapshot)
    assert torch.equal(
        cortex.synaptic_mesh.population_state,
        torch.arange(8).view(1, 8).float(),
    )


def test_nmda_gain_modulates_recurrent_mesh_plasticity_only():
    from ziwago.cortex.moe_cortex import CorticalSynapticMesh

    def trained_mesh(nmda_gain):
        mesh = CorticalSynapticMesh(
            n_zones=1, n_population=2, seed=29,
            connections_per_source=2, learning_rate=0.1)
        targets = torch.tensor([[[0, 1], [0, 1]]])
        mesh.zone_targets.copy_(targets)
        mesh.recurrent_targets.copy_(targets[0])
        mesh.zone_connection_weights.fill_(0.5)
        mesh.recurrent_connection_weights.fill_(0.5)
        zone_trace = torch.ones_like(mesh.zone_connection_weights)
        recurrent_trace = torch.ones_like(mesh.recurrent_connection_weights)
        mesh.learn(
            torch.tensor([[1.0, -1.0]]), dopamine=0.5,
            eligibility_by_tick=[zone_trace],
            recurrent_eligibility_by_tick=[recurrent_trace],
            recurrent_plasticity_gain_by_tick=[nmda_gain],
            temporal_credit_denominator=1)
        return mesh

    baseline = trained_mesh(1.0)
    potentiated = trained_mesh(2.0)

    assert torch.equal(
        baseline.zone_connection_weights,
        potentiated.zone_connection_weights)
    assert not torch.equal(
        baseline.recurrent_connection_weights,
        potentiated.recurrent_connection_weights)
    assert torch.isfinite(potentiated.recurrent_connection_weights).all()

    with pytest.raises(ValueError, match="NMDA plasticity gain"):
        trained_mesh(2.1)
