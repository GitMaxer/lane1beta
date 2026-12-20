from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_v19_spiking_language import tiny_core
from ziwago.organism.integrated import IntegrationConfig


def test_token_theta_advances_once_per_presented_token_not_per_dwell_tick():
    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig(
        dual_hippocampus_enabled=True,
        hippo_theta_mode="token",
        hippo_theta_cycle_steps=8,
        ticks_per_token=3,
    ))
    life = core.life
    theta = life.hippo.theta

    life.present(core, torch.ones(64))
    assert theta._token_index == 1
    assert life.hippo.tick_n == 3
    assert life._last_hippo.theta["clock_domain"] == "token"
    assert life._last_hippo.theta["clock_advanced"] is False

    life.present_fast(core, torch.ones(64))
    assert theta._token_index == 2

    # A raw physical tick (for example during sleep or an internal process)
    # must not silently count as a new surface-token event in token mode.
    life.tick(core, torch.zeros(64))
    assert theta._token_index == 2


def test_physical_theta_modes_still_advance_on_physical_ticks():
    from ziwago.memory.dual_hippocampus import ThetaClock

    clock = ThetaClock(mode="fast", cycle_steps=8)
    start = clock.t
    state = clock.step(token_event=False)

    assert clock.t > start
    assert state["clock_domain"] == "physical_time"
    assert state["clock_advanced"] is True


def test_token_theta_can_be_read_without_advancing_its_event_counter():
    from ziwago.memory.dual_hippocampus import ThetaClock

    clock = ThetaClock(mode="token", cycle_steps=8)
    state = clock.step(token_event=False)

    assert clock._token_index == 0
    assert state["clock_domain"] == "token"
    assert state["clock_advanced"] is False
    assert clock.step(token_event=True)["clock_advanced"] is True
    assert clock._token_index == 1
