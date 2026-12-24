from __future__ import annotations

import pytest
import torch

from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.moe_cortex import CorticalSynapticMesh, SparselyGatedCorticalMoE
from ziwago.organism.flat import _move_runtime_tree
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.physiology import OrganismPhysiology
from ziwago.organism.integrated import resample_sector_gain
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.thalamus.trn import TRN


def test_pdsr_telemetry_is_opt_in_and_counts_post_mask_edges():
    syn_off = GenesisSynapse(64, 64, USSynapseCfg(), "off", seed=700)
    syn_on = GenesisSynapse(
        64, 64, USSynapseCfg(), "on", seed=700, collect_telemetry=True)
    x = torch.zeros(2, 64)
    x[0, (1, 7, 23)] = 1.0
    x[1, (7, 31)] = 1.0

    out_off, gate_off = syn_off.drive_pdsr(x, return_transmission_gate=True)
    out_on, gate_on = syn_on.drive_pdsr(x, return_transmission_gate=True)

    assert torch.equal(out_off, out_on)
    assert torch.equal(gate_off[0], gate_on[0])
    assert torch.equal(gate_off[1], gate_on[1])
    assert syn_off.get_telemetry()["enabled"] is False
    expected = int((syn_on.mask
                    & gate_on[1].any(dim=0).unsqueeze(1)
                    & gate_on[0].any(dim=0).unsqueeze(0)).sum())
    telemetry = syn_on.get_telemetry()
    assert telemetry["enabled"] is True
    assert telemetry["useful_nnz"] == expected
    assert telemetry["cumulative_useful_nnz"] == expected
    assert telemetry["structural_synapses"] == int(syn_on.mask.sum())
    assert telemetry["useful_fraction"] == pytest.approx(
        expected / max(1, telemetry["structural_synapses"]))


def test_mesh_telemetry_switch_does_not_change_forward_or_state():
    mesh_off = CorticalSynapticMesh(
        n_zones=3, n_population=32, seed=701, connections_per_source=3)
    mesh_on = CorticalSynapticMesh(
        n_zones=3, n_population=32, seed=701, connections_per_source=3,
        collect_telemetry=True)
    spikes = torch.zeros(3, 2, 32)
    spikes[0, :, (1, 4, 8)] = 1.0
    spikes[2, 0, (3, 9)] = 1.0
    weights = torch.tensor([0.6, 0.1, 0.3])

    off = mesh_off.integrate(spikes, weights, None, tick_id=1)
    on = mesh_on.integrate(spikes, weights, None, tick_id=1)

    assert torch.equal(off.activity, on.activity)
    assert torch.equal(off.winner_zone, on.winner_zone)
    assert torch.equal(off.final_source, on.final_source)
    assert torch.equal(mesh_off.eligibility, mesh_on.eligibility)
    assert torch.equal(mesh_off.recurrent_eligibility, mesh_on.recurrent_eligibility)
    assert off.telemetry == {}
    assert on.telemetry["input_event_norm"] == pytest.approx(float(spikes.norm()))


def test_moe_telemetry_is_opt_in_and_does_not_change_forward():
    torch.set_num_threads(1)
    cortex_off = SparselyGatedCorticalMoE(
        n_columns=2, neurons_per_column=32, n_in=32, seed=702)
    cortex_on = SparselyGatedCorticalMoE(
        n_columns=2, neurons_per_column=32, n_in=32, seed=702,
        collect_telemetry=True)
    for cortex in (cortex_off, cortex_on):
        for column in cortex.columns:
            column.pyr.cfg.stochastic = False
    x = torch.linspace(-0.2, 0.3, 32)

    off = cortex_off.step(x, learn=False)
    on = cortex_on.step(x, learn=False)

    assert torch.equal(off.zone_spikes, on.zone_spikes)
    assert torch.equal(off.mesh_activity, on.mesh_activity)
    assert torch.equal(off.gating_weights, on.gating_weights)
    assert off.zone_event_frames[0].recurrent_telemetry is None
    assert on.zone_event_frames[0].recurrent_telemetry is not None
    decoder_off = SpikingLanguageLoop(cortex_off, seed=705)
    decoder_on = SpikingLanguageLoop(cortex_on, seed=705, collect_telemetry=True)
    token_ids = [2, 5, 9]
    decoder_off.ensure_tokens(token_ids)
    decoder_on.ensure_tokens(token_ids)
    scores_off = decoder_off.predict(off, token_ids)
    scores_on = decoder_on.predict(on, token_ids)
    assert torch.equal(scores_off, scores_on)


def test_runtime_tree_preserves_tensor_aliases_and_can_skip_cpu_owner():
    shared = torch.arange(8, dtype=torch.float32)
    owner = {"left": shared, "right": shared}
    skipped = {"chemistry": torch.tensor([1.0])}
    root = {"state": owner, "chemistry": skipped}

    result = _move_runtime_tree(
        root, torch.device("cpu"), skip_ids={id(skipped)})

    assert result is root
    assert root["state"]["left"] is root["state"]["right"]
    assert root["chemistry"] is skipped
    assert root["state"]["left"].device.type == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime unavailable")
def test_sector_gain_resampling_preserves_input_device_and_values():
    cpu = torch.tensor([0.1, 0.8, 0.3, 0.6, 0.2])
    cuda = cpu.cuda()
    expected = resample_sector_gain(cpu, 17)
    actual = resample_sector_gain(cuda, 17)
    assert actual.device.type == "cuda"
    torch.testing.assert_close(actual.cpu(), expected, rtol=0.0, atol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime unavailable")
def test_runtime_tree_moves_shared_tensor_once_to_cuda():
    shared = torch.arange(8, dtype=torch.float32)
    root = {"left": shared, "right": shared}

    _move_runtime_tree(root, torch.device("cuda:0"))

    assert root["left"].device.type == "cuda"
    assert root["left"] is root["right"]
    assert torch.equal(root["left"].cpu(), torch.arange(8, dtype=torch.float32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime unavailable")
def test_small_flat_device_transfer_runs_real_cortical_tick():
    torch.set_num_threads(1)
    def build():
        organism = ZiwagoPureSynapticDialogueOrganismV14.__new__(
            ZiwagoPureSynapticDialogueOrganismV14)
        organism.collect_telemetry = False
        organism.moe_cortex = SparselyGatedCorticalMoE(
            n_columns=2, neurons_per_column=32, n_in=32, seed=703)
        organism.spiking_language_loop = SpikingLanguageLoop(
            organism.moe_cortex, seed=704)
        organism.spiking_language_loop.ensure_tokens([3, 7, 11])
        organism.chemistry = OrganismPhysiology(2)
        for column in organism.moe_cortex.columns:
            column.pyr.cfg.stochastic = False
        return organism

    cpu_organism = build()
    cuda_organism = build().to("cuda:0")
    assert cuda_organism.moe_cortex.w_router.device.type == "cuda"
    assert cuda_organism.chemistry.zone_load.device.type == "cpu"

    cpu_result = cpu_organism.moe_cortex.step(torch.zeros(32), learn=False)
    cuda_result = cuda_organism.moe_cortex.step(
        torch.zeros(32, device="cuda:0"), learn=False)
    cpu_scores = cpu_organism.spiking_language_loop.predict(cpu_result, [3, 7, 11])
    cuda_scores = cuda_organism.spiking_language_loop.predict(
        cuda_result, [3, 7, 11])

    assert cuda_result.zone_spikes.device.type == "cuda"
    assert cuda_result.mesh_activity.device.type == "cuda"
    torch.testing.assert_close(
        cuda_result.zone_spikes.cpu(), cpu_result.zone_spikes, rtol=0.0, atol=1e-5)
    torch.testing.assert_close(
        cuda_result.mesh_activity.cpu(), cpu_result.mesh_activity,
        rtol=0.0, atol=1e-5)
    torch.testing.assert_close(cuda_scores.cpu(), cpu_scores, rtol=0.0, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime unavailable")
def test_trn_step_aligns_l6_and_attention_to_sensory_device():
    cpu_trn = TRN(4)
    cuda_trn = TRN(4)
    l6 = torch.tensor([0.1, 0.6, 0.8, 0.2])
    ast = torch.tensor([0.8, 0.1, 0.5, 0.3])
    sensory_cpu = torch.tensor([0.2, 0.0, 0.4, 0.1])
    cpu_gate = cpu_trn.step(l6, ast, sensory_drive=sensory_cpu)
    cuda_gate = cuda_trn.step(
        l6, ast, sensory_drive=sensory_cpu.cuda())
    assert cuda_gate.device.type == "cuda"
    assert cuda_trn.l6_dc.device.type == "cuda"
    torch.testing.assert_close(cuda_gate.cpu(), cpu_gate, rtol=0.0, atol=1e-5)
