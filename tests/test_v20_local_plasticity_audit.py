import pytest
import torch

from ziwago.config import USSynapseCfg
from ziwago.core.dendrite import DendriticTree
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.moe_cortex import CorticalSynapticMesh


@pytest.mark.parametrize("sign,error,post", [
    ("exc", 1.0, 1.0),
    ("inh", -1.0, 0.0),
])
def test_synaptic_intelligence_uses_applied_not_clipped_weight_motion(sign, error, post):
    syn = GenesisSynapse(1, 1, USSynapseCfg(sign=sign, density=1.0), seed=3)
    slow_bounds = syn._slow_weight_bounds()
    fast_bounds = syn._fast_weight_bounds()
    syn.externally_clocked = True
    syn.w_slow.fill_(slow_bounds[1] if sign == "exc" else slow_bounds[0])
    syn.w_fast.fill_(fast_bounds[1] if sign == "exc" else fast_bounds[0])
    before_slow = syn.w_slow.clone()
    before_fast = syn.w_fast.clone()

    syn.learn(
        torch.tensor([[error]]), torch.ones(1, 1), torch.tensor([[post]]),
        f_mod=1.0, da_phasic=0.0,
    )

    assert torch.equal(syn.w_slow, before_slow)
    assert torch.equal(syn.w_fast, before_fast)
    assert torch.count_nonzero(syn.si_omega) == 0


def test_apical_gate_teacher_does_not_repeat_basal_dendrite_updates():
    tree = DendriticTree(4, 6, n_branch=3, seed=13)
    tree._last_on = torch.ones(1, tree.n, tree.k)
    alpha_before = tree.alpha.clone()
    syn_before = tree.w_syn.clone()
    apical_before = tree.w_apical_gate.clone()

    update_norm = tree.learn_apical_gate(torch.ones(1, tree.n), f_mod=0.4)

    assert update_norm > 0.0
    assert torch.equal(tree.alpha, alpha_before)
    assert torch.equal(tree.w_syn, syn_before)
    assert not torch.equal(tree.w_apical_gate, apical_before)


def test_mesh_task_modulation_scales_both_learning_paths_and_zero_is_noop():
    credit = torch.tensor([0.0, 0.2, 0.6, 1.0])
    low = CorticalSynapticMesh(1, 4, seed=17, connections_per_source=2)
    high = CorticalSynapticMesh(1, 4, seed=17, connections_per_source=2)
    for mesh in (low, high):
        mesh.eligibility.fill_(1.0)
        mesh.recurrent_eligibility.fill_(1.0)

    low_zone_before = low.zone_connection_weights.clone()
    low_recurrent_before = low.recurrent_connection_weights.clone()
    high_zone_before = high.zone_connection_weights.clone()
    high_recurrent_before = high.recurrent_connection_weights.clone()
    low.learn(credit, dopamine=0.2, task_modulation=0.25)
    low_norm = low.last_update_norm
    high.learn(credit, dopamine=0.2, task_modulation=1.0)
    high_norm = high.last_update_norm
    low_zone_delta = (low.zone_connection_weights - low_zone_before).norm()
    low_recurrent_delta = (low.recurrent_connection_weights - low_recurrent_before).norm()
    high_zone_delta = (high.zone_connection_weights - high_zone_before).norm()
    high_recurrent_delta = (high.recurrent_connection_weights - high_recurrent_before).norm()

    assert low_norm > 0.0
    # Row normalization makes applied deltas nonlinear even though the
    # pre-normalization rule is linear in task_modulation.
    assert high_norm > low_norm
    assert high_zone_delta > low_zone_delta
    assert high_recurrent_delta > low_recurrent_delta
    assert low_norm == pytest.approx(torch.sqrt(
        low_zone_delta.square() + low_recurrent_delta.square()).item())
    assert high_norm == pytest.approx(torch.sqrt(
        high_zone_delta.square() + high_recurrent_delta.square()).item())
    assert not torch.equal(low.zone_connection_weights, high.zone_connection_weights)
    assert not torch.equal(low.recurrent_connection_weights, high.recurrent_connection_weights)

    before_zone = high.zone_connection_weights.clone()
    before_recurrent = high.recurrent_connection_weights.clone()
    updates = high.total_updates
    assert high.learn(credit, dopamine=0.2, task_modulation=0.0) == 0.0
    assert high.total_updates == updates
    assert torch.equal(high.zone_connection_weights, before_zone)
    assert torch.equal(high.recurrent_connection_weights, before_recurrent)
