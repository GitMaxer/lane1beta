"""Small checks for candidate isolation and interference constraints."""
from unittest.mock import patch

import pytest
import torch

from test_wake_stability import history, make_loop
from tools.probes.swr.run import curriculum
from tools.probes.wake.consolidate import consolidate
from tools.probes.wake.protection import (
    floor_for, project, protected_fit, recombine, score,
)
from ziwago.organism.trainer_handoff import data_sha256


def test_recombined_prompts_use_only_training_words_outside_evaluation():
    class Tokenizer:
        def encode_text(self, text):
            return [text]
    cases = curriculum(Tokenizer())
    train = [q for q in cases if q.split == "train"]
    probes = recombine(train)
    assert len({q.prompt for q in probes+cases}) == 32
    assert {q.target for q in probes} == {q.target for q in train}
    assert {s for q in probes for s in q.prompt.split()} == {s for q in train for s in q.prompt.split()}
    with pytest.raises(ValueError):
        recombine(cases[:8])


def test_project_corrects_competing_writes_including_a_frozen_rival():
    w = torch.tensor([[2., 0., 1.], [0., 2., 0.]])
    proposal = torch.tensor([[0., 3., 1.], [3., 0., 0.]])
    x = torch.eye(2)
    installed, count = project(w, proposal, [0, 1], x, [0, 1], [.5, .5])
    assert count > 0 and min(score(installed, x, [0, 1])[0]) >= .5
    assert torch.equal(installed[:, 2], w[:, 2])
    assert (installed-w).norm() <= (proposal-w).norm() + 1e-5
    assert torch.equal(w, torch.tensor([[2., 0., 1.], [0., 2., 0.]]))
    assert project(w, w, [0, 1], x, [0, 1], [.5, .5])[1] == 0
    proposal[0, 2] += 1
    with pytest.raises(ValueError, match="frozen"):
        project(w, proposal, [0, 1], x, [0, 1], [.5, .5])


def test_frozen_column_can_be_the_only_competitor():
    w = torch.tensor([[2., 1.]])
    update, steps = project(w, torch.tensor([[.1, 1.]]), [0], torch.ones(1, 1), [0], [.35])
    assert steps and update[0, 0] >= 1.35 and update[0, 1] == 1.


def test_incompatible_constraints_abstain():
    w = torch.tensor([[1., 0.]])
    x = torch.ones(2, 1)
    result, count = project(w, w.flip(1), [0, 1], x, [0, 1], [.2, .2], sweeps=5)
    assert result is None and count == 5
    assert floor_for("cross", 0, .1, -3.) == .35
    assert floor_for("last", 0, -2., 1.5) == .75
    assert floor_for("middle", 1, 2., -.5) == 1.


def test_proposal_is_disposable_and_abstention_leaves_owner_unchanged():
    loop = make_loop()
    bank = history(loop)
    before = loop.w_projector.clone()
    with patch("tools.probes.wake.protection.project", return_value=(None, 1)):
        logged = protected_fit(loop, bank, ["a"], {"cross": {}})
    assert logged["skip"] == "no_certified_step" and logged["movement"] == 0.
    assert torch.equal(before, loop.w_projector)
    assert logged["after"] == data_sha256(before)
    assert logged["proposal"] == consolidate(loop, bank, ["a"], "multi")


def test_actual_certificate_uses_all_available_train_snapshots():
    loop = make_loop()
    bank = history(loop)
    entry = loop.w_projector.clone()
    result = protected_fit(loop, bank, ["a"], {"cross": {}, "preview": {}})
    assert not result["skip"] and result["movement"] <= result["proposal"]["movement"] + 1e-5
    assert all(r["installed"] >= r["floor"] for r in result["checks"] if r["floor"] > 0)
    assert torch.equal(entry[:, 3:], loop.w_projector[:, 3:])


def test_failed_installation_check_restores_weights():
    loop = make_loop()
    before = loop.w_projector.clone()

    def reject_installed(w, *args):
        if w is loop.w_projector and not torch.equal(w, before):
            raise RuntimeError("injected check failure")
        return score(w, *args)

    with patch("tools.probes.wake.protection.score", side_effect=reject_installed):
        with pytest.raises(RuntimeError, match="injected"):
            protected_fit(loop, history(loop), ["a"], {"cross": {}})
    assert torch.equal(before, loop.w_projector)
