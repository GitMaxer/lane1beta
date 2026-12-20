import torch

from ziwago.core.dendrite import DendriticTree


def _step(tree, x):
    tree.step(x, torch.zeros(tree.n))


def test_centered_zero_feedforward_drive_gets_no_alpha_credit():
    tree = DendriticTree(n_neurons=2, n_in=4, n_branch=3, seed=4)
    tree.center_basal_drive = True
    x = torch.zeros(4)
    _step(tree, x)

    assert torch.count_nonzero(tree._last_branch_act).item() == 0
    alpha_before = tree.alpha.clone()
    tree.learn(error=torch.ones(tree.n), x_in=x)
    assert torch.equal(tree.alpha, alpha_before)


def test_centered_nonzero_basal_signal_receives_alpha_credit():
    tree = DendriticTree(n_neurons=2, n_in=4, n_branch=3, seed=4)
    tree.center_basal_drive = True
    x = torch.full((4,), 3.0)
    _step(tree, x)

    assert torch.count_nonzero(tree._last_branch_act).item() > 0
    alpha_before = tree.alpha.clone()
    tree.learn(error=torch.ones(tree.n), x_in=x)
    assert not torch.equal(tree.alpha, alpha_before)


def test_uncentered_mode_keeps_raw_branch_credit():
    tree = DendriticTree(n_neurons=2, n_in=4, n_branch=3, seed=4)
    x = torch.zeros(4)
    _step(tree, x)

    assert torch.count_nonzero(tree._last_branch_act).item() > 0
    alpha_before = tree.alpha.clone()
    tree.learn(error=torch.ones(tree.n), x_in=x)
    assert not torch.equal(tree.alpha, alpha_before)


def test_learn_without_branch_cache_is_noop():
    tree = DendriticTree(n_neurons=2, n_in=4, n_branch=3, seed=4)
    del tree._last_branch_act

    assert tree.learn(error=torch.ones(tree.n), x_in=torch.zeros(4)) == 0.0
