"""Regression contracts for one-shot, bounded action-selection requests."""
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

from test_v19_spiking_language import tiny_core
from ziwago.organism_core import ZiwagoOrganism


def _facade(core):
    # Exercise the public method without constructing the large default model.
    return SimpleNamespace(core_organism=core)


@pytest.mark.parametrize("budget", [0, 1.5, True, float("nan")])
def test_invalid_action_budget_is_rejected_before_request_state_mutates(budget):
    core = tiny_core()
    core.enable_integrated_organism()
    life = core.life
    life.action_context.fill_(0.125)
    life.action_evidence.fill_(0.25)
    life.actions.acc.fill_(0.5)
    before_context = life.action_context.clone()
    before_evidence = life.action_evidence.clone()
    before_acc = life.actions.acc.clone()
    life.cfg.decision_budget_ms = budget

    with pytest.raises(ValueError, match="decision_budget_ms"):
        ZiwagoOrganism.select_action(
            _facade(core), torch.ones(life.n_input), [0, 0, 0, 0, 0, 0, 1])

    assert torch.equal(life.action_context, before_context)
    assert torch.equal(life.action_evidence, before_evidence)
    assert torch.equal(life.actions.acc, before_acc)


def test_uncommitted_selection_clears_request_evidence_and_accumulator():
    core = tiny_core()
    core.enable_integrated_organism()
    life = core.life
    life.cfg.decision_budget_ms = 3
    life.actions.acc.fill_(0.25)
    calls = []

    def no_commit(_core, _context):
        calls.append(1)
        life.action_result = {
            "action": -1, "committed": False, "new_commit": False,
            "decision_id": None, "bg_release": 0.0,
        }

    life.tick = no_commit
    result = ZiwagoOrganism.select_action(
        _facade(core), torch.ones(life.n_input), [0, 0, 0, 0, 0, 0, 1])

    assert len(calls) == 3
    assert result["budget_exhausted"] is True
    assert result["sleep_interrupted"] is False
    assert result["selection_status"] == "budget_exhausted"
    assert torch.count_nonzero(life.action_evidence) == 0
    assert torch.count_nonzero(life.actions.acc) == 0


def test_sleep_interruption_is_distinguished_from_budget_exhaustion():
    core = tiny_core()
    core.enable_integrated_organism()
    life = core.life
    life.cfg.decision_budget_ms = 5
    life.action_evidence[6] = 1.0
    life.actions.acc.fill_(0.25)

    def sleep_before_commit(_core, _context):
        core.chemistry.is_awake = False
        life.action_result = {
            "action": -1, "committed": False, "new_commit": False,
            "decision_id": None, "bg_release": 0.0,
        }

    life.tick = sleep_before_commit
    result = ZiwagoOrganism.select_action(
        _facade(core), torch.ones(life.n_input), [0, 0, 0, 0, 0, 0, 1])

    assert result["budget_exhausted"] is False
    assert result["sleep_interrupted"] is True
    assert result["selection_status"] == "sleep_interrupted"
    assert torch.count_nonzero(life.action_evidence) == 0
    assert torch.count_nonzero(life.actions.acc) == 0


def test_new_selection_does_not_replace_an_existing_pending_ticket():
    core = tiny_core()
    core.enable_integrated_organism()
    life = core.life
    old_context = torch.full((life.n_input,), 0.125)
    old_evidence = torch.tensor([0., 0., 1., 0., 0., 0., 0.])
    life.action_context = old_context.clone()
    life.action_evidence = old_evidence.clone()
    life.action_result = {
        "action": 2, "committed": True, "new_commit": True,
        "decision_id": 17, "bg_release": 0.4,
    }
    life.actions.pending = {"action": 2, "decision_id": 17, "age_ms": 4.0}
    time_before = core.chemistry.time_ms

    result = ZiwagoOrganism.select_action(
        _facade(core), torch.full((life.n_input,), -0.5), [0, 0, 0, 0, 0, 0, 1])

    assert result["pending_existing"] is True
    assert result["selection_status"] == "pending_existing"
    assert result["new_commit"] is False
    assert result["decision_id"] == 17 and result["action"] == 2
    assert life.actions.pending["decision_id"] == 17
    assert torch.equal(life.action_context, old_context)
    assert torch.equal(life.action_evidence, old_evidence)
    assert core.chemistry.time_ms == time_before


def test_committed_evidence_is_consumed_once_and_does_not_recommit_after_expiry():
    core = tiny_core()
    core.enable_integrated_organism()
    life = core.life
    life.actions.cfg.decision_threshold = 1e-6
    life.action_evidence[6] = 1.0

    life.tick(core, torch.ones(life.n_input) * 0.1)

    assert life.action_result["new_commit"] is True
    assert life.actions.pending is not None
    assert torch.count_nonzero(life.action_evidence) == 0
    life.actions.pending["age_ms"] = life.actions.cfg.credit_horizon_ms
    life.tick(core, torch.ones(life.n_input) * 0.1)
    assert life.action_result["expired"] is True
    assert life.actions.pending is None
    life.tick(core, torch.ones(life.n_input) * 0.1)
    assert life.action_result["committed"] is False
    assert life.action_result["new_commit"] is False

