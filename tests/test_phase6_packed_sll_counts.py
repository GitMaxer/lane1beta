"""Exact observation/credit counts, preserving pre-packing per-frame GEMV."""
from types import SimpleNamespace

import pytest
import torch

from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from test_nightlab_10_language_credit import owner, present, digest


@pytest.mark.parametrize('telemetry', [False, True])
@pytest.mark.parametrize('recurrent_only', [False, True])
@pytest.mark.parametrize('mixed_devices', [False, pytest.param(True, marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_integer_counts_preserve_independent_raw_and_final_source_gates(
        telemetry, recurrent_only, mixed_devices):
    moe = SparselyGatedCorticalMoE(n_columns=2, neurons_per_column=64, n_in=16, seed=7)
    loop = SpikingLanguageLoop(moe, seed=9, collect_telemetry=telemetry)
    loop.ensure_tokens([10, 20, 30])
    raw = torch.zeros(2, 1, 64)
    raw[0, 0, :5] = 1.
    raw2 = torch.zeros_like(raw)
    raw2[1, 0, 4:7] = -1.
    final = torch.full((1,64), -2, dtype=torch.long)
    if not recurrent_only:
        final[0, :2] = 0
    final2 = torch.full_like(final,-2)
    # The legacy winner mask is deliberately contradictory on frame 1;
    # final-source takes precedence. Frame 2 uses the compatibility mask.
    winners = torch.full_like(final, -1)
    if mixed_devices:
        raw2 = raw2.cuda()
        final2 = final2.cuda()
    frames = (
        SimpleNamespace(tick_id=1, spikes_by_zone=raw, mesh_activity=torch.ones(1,64),
                        mesh_final_source=final, mesh_winner_zones=winners),
        SimpleNamespace(tick_id=2, spikes_by_zone=raw2, mesh_activity=torch.ones(1,64)*2,
                        mesh_winner_zones=final2),
    )
    out = SimpleNamespace(zone_event_frames=frames, active_expert_ids=[0,1],
                          gating_weights=torch.tensor([.5,.5]))
    features=loop.cortical_features(out)
    assert loop.last_zonal_source_mask_count == loop.last_zonal_spike_count == 8
    assert loop.last_zonal_source_mask_any is True
    assert loop.last_mesh_winner_count == (0 if recurrent_only else 2)
    assert loop.last_final_mesh_zonal_source_mask_any is (not recurrent_only)
    assert loop.last_spike_nonzero is (not recurrent_only)
    assert torch.count_nonzero(loop.last_mesh_population_ticks[1]) == 0
    if recurrent_only:
        assert torch.count_nonzero(features) == 0
    else:
        assert torch.equal(loop.last_mesh_population_ticks[0], torch.ones(64))
        assert torch.count_nonzero(features) > 0


@pytest.mark.parametrize('telemetry', [False, True])
@pytest.mark.parametrize('silent', [False, True])
def test_packed_counts_actual_native_population_owner_credit(telemetry, silent):
    c,loop = owner(telemetry=telemetry,population=True)
    if silent:
        for col in c.moe_cortex.columns:
            col.pyr.theta.copy_(col.pyr.theta_base+1e6)
    out=present(c,plastic=not silent)
    winners=sum(int((f.mesh_final_source>=0).sum().item()) for f in out.zone_event_frames)
    source=sum(int(f.spikes_by_zone.count_nonzero().item()) for f in out.zone_event_frames)
    scores=loop.predict(out,loop.token_ids)
    assert loop.last_zonal_source_mask_count==source
    assert loop.last_mesh_winner_count==winners
    assert loop.last_spike_nonzero is (winners>0)
    start=digest(c); updates=loop.total_updates
    result=loop.learn(out,1,loop.token_ids)
    if silent:
        assert winners==0 and not scores.any() and result['updated'] is False
        assert digest(c)==start and loop.total_updates==updates
    else:
        assert winners>0 and result['updated'] is True
        assert result['mesh_winner_count']==winners and loop.total_updates==updates+1
