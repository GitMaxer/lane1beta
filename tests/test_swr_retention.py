"""Small CPU controls for the native SWR preference and optional transfer."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tools.probes.swr.priority import condition_windows, forgetting
from tools.probes.swr.replay import native_bank, reweight
from tools.probes.swr.transfer import confirmed, transfer


def observation(first=2., stop=1., wrong=None):
    decisions = [3 if wrong == "word" else 1, 4 if wrong == "stop" else 2]
    exact = wrong is None
    if wrong == "silent":
        decisions.pop()
    ranks = [dict(target=target, prefix=decisions[:i], full_vocabulary_count=50257,
                  eventful=i < len(decisions), winner=decisions[i] if i < len(decisions) else None,
                  margin=margin) for i, (target, margin) in enumerate(((1, first), (2, stop)))]
    return dict(case_id="learned", target=1, split="train", family="A", decision_ids=decisions,
                full_rank=ranks, learned_eos=decisions[-1] == 2, native_surface_verified=True,
                exact_eos=exact, eventless_decisions=int(wrong == "silent"))


def test_selects_erosion_of_the_word_or_the_matching_prefix_stop():
    acquired = observation()
    assert forgetting([acquired], observation(first=1.), 2)["risk"] == .5
    assert forgetting([acquired], observation(stop=.25), 2)["risk"] == .75
    assert forgetting([acquired], observation(first=3.), 2)["risk"] == 0.
    for kind in ("word", "stop", "silent"):
        lost = observation(wrong=kind)
        assert forgetting([acquired], lost, 2)["reason"] == "lost_"+kind
        assert forgetting([lost], lost, 2)["risk"] == 0.
        assert forgetting([lost, acquired], lost, 2)["risk"] == 1.


def test_heldout_and_wrong_prefix_cannot_supply_a_priority():
    r = observation()
    with pytest.raises(ValueError, match="training"):
        forgetting([dict(r, split="heldout")], r, 2)
    with pytest.raises(ValueError, match="history"):
        forgetting([dict(r, case_id="other")], r, 2)
    broken = observation()
    broken["full_rank"][1]["prefix"] = [5]
    with pytest.raises(ValueError, match="prefix"):
        forgetting([r], broken, 2)


def test_native_auto_direction_and_trajectory_not_independent_top_k():
    prior = torch.tensor([.1, .2, .3, .4])
    prepared = (None, torch.tensor([1., 1., 1., 8.]), [0]*4, False, prior, 2)
    stock, info = reweight(prepared, [1., 0., 0., .5], False)
    assert stock[4] is prior and info["windows"][-1] == [3, 2]
    changed, plan = reweight(prepared, [1., 0., 0., .5], True)
    assert changed[4].tolist() == [1., 0., 0., 0.]
    assert all(changed[i] is prepared[i] for i in (0, 1, 2, 3, 5))
    assert plan["expected"] > info["expected"]
    assert torch.equal(prior, torch.tensor([.1, .2, .3, .4]))


def test_ties_keep_prior_odds_and_unsupported_starts_stay_excluded():
    p = [.2, .4, .4, 0.]
    paths = [[0, 1], [1, 0], [1, 2], [2, 3]]
    assert condition_windows(p, paths, [0.]*4)[0] == p
    weights, _ = condition_windows(p, paths, [.5, 0., .2, 1.])
    assert weights == pytest.approx([1/3, 2/3, 0., 0.])
    with pytest.raises(ValueError, match="trajectory"):
        condition_windows(p, paths[:-1]+[[0, 2]], [.5]*4)
    with pytest.raises(ValueError, match="risk"):
        condition_windows(p, paths, [0., 1., 0., float("nan")])


def test_match_complete_native_token_key_and_terminal_receipt():
    case = SimpleNamespace(key="c", prompt="p", target=10, split="train")
    payload = dict(key="7:8:-1:10:2", target_ids=[10, 2], learning_receipt=dict(
        prefix_ids=[10], target_position=1, target_token_id=2, pair_id="p", loss_status="scored"))
    owner = SimpleNamespace(episodes=[(None, None, None, 1., 0., payload)])
    core = SimpleNamespace(life=SimpleNamespace(hippo=owner), eos_token_id=2, encode_text=lambda p: [7, 8])
    assert native_bank(core, [case])[1][0]["case_id"] == "c"
    payload["key"] = "9:8:-1:10:2"
    with pytest.raises(ValueError, match="unique"):
        native_bank(core, [case])


def test_transfer_requires_real_movement_and_has_no_unconfirmed_writer():
    log = dict(bank=[dict(case_id="a"), dict(case_id="b")],
               writes=[dict(index=0, updates=2, changed=0, l1=0.),
                       dict(index=1, updates=2, changed=1, l1=.1)])
    assert confirmed(log) == ["b"]
    from test_wave36_prediction_provenance import fixture
    from ziwago.cortex.spiking_language import SpikingLanguageLoop
    m, _, _ = fixture()
    loop = SpikingLanguageLoop(m, seed=13)
    loop.ensure_tokens(range(8))
    x = torch.eye(4, loop.d_features)
    bank = {"a": (x[:2], (0, 1)), "b": (x[2:], (2, 1))}
    old = loop.w_projector.clone()
    with patch("tools.probes.swr.transfer.frozen_competitor_fit", side_effect=AssertionError):
        assert transfer(loop, bank, [])["skip"] == "no_confirmed_pair"
    assert torch.equal(old, loop.w_projector)
    fit = transfer(loop, bank, confirmed(log))
    assert fit["admitted"] == ["b"] and fit["active"] == [1, 2]
    assert 0 < fit["movement"] <= fit["cap"] + 1e-5
    assert torch.equal(old[:, [0, 3, 4, 5, 6, 7]], loop.w_projector[:, [0, 3, 4, 5, 6, 7]])
    for a, b in zip(fit["margins_before"], fit["margins_after"]):
        if a > 0:
            assert b >= a/2


def test_audit_rejects_an_early_or_incomplete_wake():
    from tools.probes.swr.audit import audit, check_sleep
    with pytest.raises(ValueError, match="expected start"):
        audit([])
    with pytest.raises(ValueError, match="invalid bout"):
        check_sleep(dict(gate={}, events=[]), 0)


def test_audit_verifies_selected_order_and_actual_callback_budget():
    from tools.probes.swr.audit import check_plan
    cases = [str(i) for i in range(8)]
    risks = {key: {"risk": float(i < 4)} for i, key in enumerate(cases)}
    values = [risks[key]["risk"] for key in cases]
    _, plan = reweight((None, torch.ones(8), [0]*8, False, torch.ones(8)/8, 4), values, True)
    log = dict(bank=[dict(case_id=k) for k in cases], risks=values, selective=True,
               at=dict(phase="nrem", tick=2500, ado=.38, ach=.399), plan=plan,
               writes=[dict(index=i, updates=2, changed=16, l1=.1, tick=2500) for i in range(4)])
    assert check_plan(log, risks, True) == cases[:4]
    log["at"]["ado"] = .34
    with pytest.raises(ValueError, match="chemistry"):
        check_plan(log, risks, True)
    log["at"]["ado"] = .38
    log["writes"].reverse()
    with pytest.raises(ValueError, match="unsupported"):
        check_plan(log, risks, True)
