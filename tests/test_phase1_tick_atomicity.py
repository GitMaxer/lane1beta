"""Phase 1 regression: direct ``life.tick()`` transaction contract (2026-12-20).

Closes the confirmed Phase 1 blocker from ``TECHNICAL_DEBT_PLAN_2026-12-06.md``
(раздел A, строка "Прямой ``life.tick()`` не является транзакцией"): a
mid-tick exception must never leave the organism silently half-updated.

Contract under test:
* default ``tick`` is fail-stop — a mid-tick failure latches a torn-state
  report (with the measured owner divergence) and every further driving
  entry point refuses until recovery;
* input validation stays state-neutral and must not latch;
* ``atomic_tick`` rolls a failed tick back to the exact pre-tick state
  (owners, telemetry and RNG) and keeps the organism drivable;
* an incomplete rollback stays latched with rollback diagnostics.

Evidence predecessor: ``tools/probes/phase1_life_tick_failure_probe.py`` and
``logs/phase1_tick_exception_probe_20261206.log`` (chemistry advanced 0→1,
cortex stayed 0, action_context changed).
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_v19_spiking_language import tiny_core  # noqa: E402
from ziwago.organism.integrated import (  # noqa: E402
    IntegrationConfig,
    TornOrganismTickError,
)


def _organism():
    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig())
    return core


def _fail_limbic(life):
    """Inject a mid-tick failure; returns a callable that removes the patch."""
    def fail(*_args, **_kwargs):
        raise RuntimeError("injected failure after chemistry and thalamic update")
    life._update_limbic = fail
    return lambda: life.__dict__.pop("_update_limbic", None)


def _fingerprint(state, prefix="", acc=None):
    """Stable within-process fingerprint of an exported runtime snapshot."""
    if acc is None:
        acc = {}
    if isinstance(state, torch.Tensor):
        acc[prefix] = (tuple(state.shape), str(state.dtype),
                       hash(state.detach().cpu().contiguous().numpy().tobytes()))
    elif isinstance(state, dict):
        for key in sorted(state, key=repr):
            _fingerprint(state[key], f"{prefix}.{key!r}", acc)
    elif isinstance(state, (list, tuple)):
        for index, item in enumerate(state):
            _fingerprint(item, f"{prefix}[{index}]", acc)
    elif isinstance(state, (bool, int, float, str, bytes, type(None))):
        acc[prefix] = state
    return acc


def test_healthy_tick_commits_and_has_no_torn_report():
    core = _organism()
    life = core.life
    out = life.tick(core, torch.full((64,), 0.2))
    assert out is not None
    assert life.torn_tick_report is None
    assert int(core.chemistry.tick) == 1
    assert int(core.moe_cortex.global_clock_tick) == 1


def test_midtick_failure_latches_torn_state_and_refuses_service():
    core = _organism()
    life = core.life
    x = torch.full((64,), 0.2)
    life.tick(core, x)
    committed_chemistry = int(core.chemistry.tick)
    committed_cortex = int(core.moe_cortex.global_clock_tick)

    _fail_limbic(life)
    with pytest.raises(RuntimeError, match="injected failure"):
        life.tick(core, x)

    report = life.torn_tick_report
    assert report is not None
    assert report["error_type"] == "RuntimeError"
    assert report["contract"] == "fail_stop"
    # The measured partial advancement is preserved in the report, not hidden:
    # chemistry advanced, the cortical clock did not.
    assert report["chemistry_tick"] == committed_chemistry + 1
    assert report["cortex_global_clock_tick"] == committed_cortex

    # Fail-stop: every driving entry point refuses while the latch is set.
    with pytest.raises(TornOrganismTickError, match="tick refused"):
        life.tick(core, x)
    with pytest.raises(TornOrganismTickError):
        life.present(core, x)
    with pytest.raises(TornOrganismTickError):
        life.present_fast(core, x)


def test_clear_torn_state_resumes_service():
    core = _organism()
    life = core.life
    x = torch.ones(64)
    life.tick(core, x)
    committed = (int(core.chemistry.tick), int(core.moe_cortex.global_clock_tick))

    restore_limbic = _fail_limbic(life)
    with pytest.raises(RuntimeError):
        life.tick(core, x)
    restore_limbic()
    life.clear_torn_state()
    assert life.torn_tick_report is None

    life.tick(core, x)
    assert (int(core.chemistry.tick), int(core.moe_cortex.global_clock_tick)) == (
        committed[0] + 1, committed[1] + 1)


def test_invalid_input_is_state_neutral_and_does_not_latch():
    core = _organism()
    life = core.life
    life.tick(core, torch.ones(64))
    committed = (int(core.chemistry.tick), int(core.moe_cortex.global_clock_tick))

    with pytest.raises(ValueError):
        life.tick(core, torch.zeros(3))  # wrong sensory width
    assert life.torn_tick_report is None
    life.tick(core, torch.ones(64))
    assert (int(core.chemistry.tick), int(core.moe_cortex.global_clock_tick)) == (
        committed[0] + 1, committed[1] + 1)


def test_atomic_tick_rolls_back_midtick_failure_exactly():
    core = _organism()
    life = core.life
    x = torch.full((64,), 0.2)
    life.tick(core, x)
    before = _fingerprint(life.export_tick_snapshot(core))

    restore_limbic = _fail_limbic(life)
    with pytest.raises(RuntimeError, match="injected failure"):
        life.atomic_tick(core, x)
    restore_limbic()

    # No latch: the transaction restored the pre-tick organism.
    assert life.torn_tick_report is None
    after = _fingerprint(life.export_tick_snapshot(core))
    differing = sorted(key for key in set(before) | set(after)
                       if before.get(key) != after.get(key))
    assert differing == [], (
        "atomic_tick left residual state after rollback; differing keys: "
        f"{differing[:16]}")

    # The organism keeps working without any manual recovery step.
    life.tick(core, x)
    assert int(core.chemistry.tick) == 2
    assert int(core.moe_cortex.global_clock_tick) == 2


def test_atomic_tick_restores_sleep_callback_owned_state():
    core = _organism()
    life = core.life
    readout = core.dendritic_plateau_readout
    core.isomorphism_dreamer = SimpleNamespace(graphs={})
    core.chemistry.phase = "nrem"
    original_advance = core.chemistry.advance

    def advance_to_rem(*args, **kwargs):
        result = original_advance(*args, **kwargs)
        core.chemistry.phase = "rem"
        return result

    core.chemistry.advance = advance_to_rem
    callback_events = []

    def sleep_callback(old_phase, new_phase):
        callback_events.append((old_phase, new_phase))
        if old_phase == "nrem" and new_phase == "rem":
            readout.w_dend_out[:, :1].add_(1.0)
            core.isomorphism_dreamer.graphs["new"] = {"edges": [("a", "b")]}

    core.external_sleep_phase_fn = sleep_callback
    before_weights = readout.w_dend_out.clone()
    _fail_limbic(life)

    with pytest.raises(RuntimeError, match="injected failure"):
        life.atomic_tick(core, torch.full((64,), 0.2))

    assert ("nrem", "rem") in callback_events
    assert torch.equal(readout.w_dend_out, before_weights)
    assert core.isomorphism_dreamer.graphs == {}
    assert core.external_sleep_phase_fn is sleep_callback
    assert life.torn_tick_report is None


def test_atomic_tick_restores_nrem_self_callback_owned_state():
    core = _organism()
    life = core.life
    readout = core.dendritic_plateau_readout
    core.isomorphism_dreamer = SimpleNamespace(graphs={})
    core.chemistry.phase = "nrem"
    callback_events = []

    def sleep_callback(old_phase, new_phase):
        callback_events.append((old_phase, new_phase))
        readout.w_dend_out[:, :1].add_(1.0)
        core.isomorphism_dreamer.graphs["nrem"] = {"edges": [("n", "r")]}

    core.external_sleep_phase_fn = sleep_callback
    before_weights = readout.w_dend_out.clone()
    _fail_limbic(life)

    with pytest.raises(RuntimeError, match="injected failure"):
        life.atomic_tick(core, torch.full((64,), 0.2))

    assert ("nrem", "nrem") in callback_events
    assert torch.equal(readout.w_dend_out, before_weights)
    assert core.isomorphism_dreamer.graphs == {}
    assert life.torn_tick_report is None


def test_atomic_tick_success_commits_one_tick():
    core = _organism()
    life = core.life
    x = torch.ones(64)
    out = life.atomic_tick(core, x)
    assert out is not None
    assert life.torn_tick_report is None
    assert int(core.chemistry.tick) == 1
    assert int(core.moe_cortex.global_clock_tick) == 1


def test_atomic_tick_incomplete_rollback_stays_torn():
    core = _organism()
    life = core.life
    life.tick(core, torch.ones(64))
    _fail_limbic(life)

    def broken_restore(_core, _state):
        raise ValueError("rollback boom")

    life.restore_tick_snapshot = broken_restore
    with pytest.raises(RuntimeError, match="rollback was incomplete"):
        life.atomic_tick(core, torch.ones(64))

    report = life.torn_tick_report
    assert report is not None
    assert report["contract"] == "fail_stop_rollback_failed"
    assert "rollback boom" in report["rollback_error"]
    with pytest.raises(TornOrganismTickError):
        life.tick(core, torch.ones(64))
