"""Wave33 owner-level Cortex guards and explicit local learning boundaries."""
import pytest
import torch

from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.organism.trainer_handoff import data_sha256


def owner():
    torch.manual_seed(121)
    return SparselyGatedCorticalMoE(3, 32, 8)


def context(**changes):
    ctx = dict(tick=1, zone_atp=torch.tensor([.9, .9, .3]),
               zone_ado=torch.tensor([.1, .1, .4]), p_release=.6,
               is_sleep_tick=False, learning_enabled=True,
               zone_learning_enabled=torch.tensor([True, True, False]))
    ctx.update(changes)
    return ctx


def sha(m):
    return data_sha256(m.export_state_dict())


def test_dormant_zone_obeys_local_learning_gate_but_ages_physics():
    m = owner()
    for col in m.columns:
        s = col.w_ff
        s.w_fast.fill_(.25)
        s.tag.fill_(.7)
        s.eligibility.fill_(.8)
        s.u_syn.fill_(.3)
    frozen = m.columns[2].w_ff
    initial = [x.clone() for x in (frozen.w_fast, frozen.tag, frozen.eligibility)]
    u = frozen.u_syn.clone()
    out = m.step(torch.ones(8), route_lock_ids=[0, 1],
                 organism_context=context(), learn=True)
    assert sorted(out.active_expert_ids) == [0, 1]
    assert all(torch.equal(x, y) for x, y in zip(initial,
               (frozen.w_fast, frozen.tag, frozen.eligibility)))
    assert not torch.equal(u, frozen.u_syn)
    # Positive control: same dormant zone changes with explicit open gate.
    n = owner()
    eligible = n.columns[2].w_ff
    eligible.w_fast.fill_(.25)
    eligible.tag.fill_(.7)
    eligible.eligibility.fill_(.8)
    n.step(torch.ones(8), route_lock_ids=[0, 1],
           organism_context=context(zone_learning_enabled=torch.ones(3, dtype=torch.bool)),
           learn=True)
    assert all(not torch.equal(x, y) for x, y in zip(initial,
               (eligible.w_fast, eligible.tag, eligible.eligibility)))


@pytest.mark.parametrize("changes", [
    {"zone_load": torch.ones(2)},
    {"zone_load": torch.tensor([.1, float("nan"), .1])},
    {"zone_atp": torch.tensor([.9, .9, float("nan")])},
    {"zone_ado": torch.tensor([.1, float("inf"), .1])},
    {"ach": float("nan")},
    {"ne_baseline": 0.},
    {"scco_sleep_gains": ((1., 1.),)},
])
def test_bad_physiology_rejected_before_public_tick_commits(changes):
    m = owner()
    initial = sha(m)
    with pytest.raises(ValueError):
        m.step(torch.ones(8), route_lock_ids=[0, 1],
               organism_context=context(**changes), learn=False)
    assert m.global_clock_tick == 0
    assert sha(m) == initial


@pytest.mark.parametrize("kw", [
    {"routing_bias": torch.tensor([float("nan"), 0., 0.])},
    {"broadcast": torch.full((32,), float("inf"))},
    {"domain_tag": 1},
])
def test_rejected_step_other_inputs_preserve_owner(kw):
    m = owner()
    initial = sha(m)
    with pytest.raises(ValueError):
        m.step(torch.ones(8), organism_context=context(), **kw)
    assert sha(m) == initial


def test_rejected_direct_router_preserves_lag_and_homeostasis():
    m = owner()
    initial = sha(m)
    with pytest.raises(ValueError, match="finite"):
        m.route_top_k_columns(torch.ones(8), routing_bias=torch.tensor([float("nan"), 0., 0.]))
    assert sha(m) == initial


@pytest.mark.parametrize("amplitude,lr", [(1e20, 1.), (3e38, 2.)])
def test_router_proposed_overflow_never_destroys_learned_row(amplitude, lr):
    m = owner()
    before = sha(m)
    with pytest.raises(ValueError, match="finite"):
        m.update_router(torch.full((8,), amplitude), [0], 1., lr=lr)
    assert sha(m) == before
    # Finite normal update still works.
    assert m.update_router(torch.ones(8), [0], 1.)["updated_rows"] == 1
    assert sha(m) != before
