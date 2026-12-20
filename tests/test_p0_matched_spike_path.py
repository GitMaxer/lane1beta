from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TESTS = ROOT / "tests"
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from test_v19_spiking_language import tiny_core
from tools.probes.p0_matched_spike_path import matched_state_spike_path_probe


def test_matched_probe_replays_state_and_holds_l5_shortlist_fixed():
    core = tiny_core()
    loop = core.spiking_language_loop
    shortlist = [101, 102, 103]
    loop.ensure_tokens(shortlist)
    generator = torch.Generator().manual_seed(911)
    loop.w_projector.copy_(torch.randn(loop.d_features, len(shortlist), generator=generator))
    x = F.normalize(torch.linspace(-1.0, 1.0, core.moe_cortex.n_in), dim=0)
    tick_before = int(core.chemistry.tick)
    rng_before = torch.get_rng_state().clone()
    generator_before = loop.generator.get_state().clone()

    first = matched_state_spike_path_probe(core, x, shortlist, target_token_id=102)
    second = matched_state_spike_path_probe(core, x, shortlist, target_token_id=102)

    assert first == second  # Each arm replays the same organism and RNG state.
    assert first["shortlist_fixed"] is True
    assert first["full_dwell_tick_count"] == core.life.cfg.ticks_per_token > 1
    assert first["route_ids_match"] is True
    assert first["arms"]["present_fast"]["ticks"] == 1
    assert first["arms"]["full_dwell"]["ticks"] == core.life.cfg.ticks_per_token
    assert first["arms"]["full_dwell"]["route_lock_ids"] == first["arms"]["present_fast"]["active_expert_ids"]
    assert len(first["arms"]["present_fast"]["tick_diagnostics"]) == 1
    assert len(first["arms"]["full_dwell"]["tick_diagnostics"]) == core.life.cfg.ticks_per_token
    for arm in first["arms"].values():
        assert arm["candidate_ids"] == shortlist
        assert arm["spike_permutation_preserved_l5"] is True
        assert arm["spike_permutation_preserved_feature_norm"] is True
    assert int(core.chemistry.tick) == tick_before
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert torch.equal(loop.generator.get_state(), generator_before)
