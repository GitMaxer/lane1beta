from dataclasses import replace
from itertools import permutations

import pytest
import torch

from tools.probes.cycles.memory import TraceBank, lessons, shared_context
from tools.probes.wake.consolidate import samples


class Tokenizer:
    def encode_text(self, text):
        return [text]


def test_all_orders_share_only_seen_training_nouns():
    cases = lessons(Tokenizer())
    for order in permutations("ABC"):
        extra = []
        first = [q for q in cases if q.family == order[0] and q.split == "train"]
        for family in order:
            new = [q for q in cases if q.family == family and q.split == "train"]
            cues = shared_context(first, new)
            assert [q.target for q in cues] == [q.target for q in new]
            assert {s for q in cues for s in q.prompt.split()} <= {
                s for q in first+new for s in q.prompt.split()}
            extra.extend(cues)
        assert len({q.prompt for q in cases+extra}) == 36
        assert len({q.key for q in cases+extra}) == 36
    with pytest.raises(ValueError):
        shared_context(first, cases[-4:])


def item():
    return replace(lessons(Tokenizer())[0], target=3)


def test_trace_capacity_preserves_first_and_latest_without_age_bonus():
    bank = TraceBank()
    a = item()
    b = replace(a, key="new", target=4)
    for tick in range(1, 7):
        x = torch.eye(2)*tick
        bank.add([a], {a.key: (x, (3, 50256))}, tick)
        x.zero_()
    bank.add([a, b], {b.key: (torch.eye(2), (4, 50256))}, 7)
    banks, report = bank.snapshot()
    assert report["ticks"] == {a.key: [1, 5, 6], b.key: [7]}
    assert report["feature_bytes"] == 64
    assert [int(r[a.key][0][0, 0]) for r in banks] == [1, 5, 6]
    _, _, mass, counts = samples(banks, [b.key], True)
    assert counts == {a.key: 3, b.key: 1}
    assert mass[:6].sum() == pytest.approx(2.) and mass[6:].sum() == 3
    assert bank.snapshot()[1] == report


def test_repeated_or_incomplete_observation_cannot_erase_a_trace():
    bank, a = TraceBank(), item()
    pairs = {a.key: (torch.eye(2), (3, 50256))}
    bank.add([a], pairs, 5)
    before = bank.snapshot()[1]
    bank.add([a], {}, 6)
    bank.add([a], pairs, 7)
    for bad, data, tick in [
        (replace(a, split="heldout"), pairs, 8),
        (replace(a, key="new"), pairs, 8),
        (a, pairs, 5),
        (a, {a.key: (torch.eye(2), (3, 2))}, 8),
        (a, {a.key: (torch.ones(1, 2), (3, 50256))}, 8),
        (a, {a.key: (torch.zeros(2, 2), (3, 50256))}, 8),
        (a, {a.key: (torch.full((2, 2), float("nan")), (3, 50256))}, 8),
    ]:
        with pytest.raises(ValueError):
            bank.add([bad], data, tick)
    assert bank.snapshot()[1] == before


def test_compressed_priority_is_identical_to_full_history():
    from test_swr_retention import observation
    from tools.probes.cycles.memory import reference
    from tools.probes.swr.priority import forgetting

    rows = [observation(wrong="stop"), observation(first=3.), observation(first=2., stop=2.),
            observation(wrong="word"), observation(first=1., stop=7.)]
    kept = rows[0]
    for i, current in enumerate(rows[1:], 1):
        assert forgetting([kept], current, 2) == forgetting(rows[:i], current, 2)
        kept = reference([kept, current], 2)
    assert kept is rows[2]
    with pytest.raises(ValueError):
        reference([kept, dict(rows[0], family="B")], 2)


def test_daytime_update_requires_no_swr_credit_and_preserves_uniform_mass():
    from test_wake_stability import history, make_loop
    from tools.probes.wake.protection import protected_fit

    loop = make_loop()
    banks = history(loop)
    before = loop.w_projector.clone()
    with pytest.raises(ValueError):
        protected_fit(loop, banks, [], {"cross": {}})
    with pytest.raises(ValueError):
        protected_fit(loop, banks, ["a"], {"cross": {}}, daytime=True)
    result = protected_fit(loop, banks, [], {"cross": {}}, daytime=True)
    assert result["proposal"]["mass"] == pytest.approx(4.)
    assert result["proposal"]["replay"] == []
    assert result["movement"] > 0 and torch.equal(loop.w_projector[:, 3:], before[:, 3:])


def test_recovery_switch_uses_existing_threshold_and_rejects_bad_readings():
    from tools.probes.cycles.run import recovery_mode

    assert recovery_mode(.8, .8) == "phase"
    assert recovery_mode(.7999, .8) == "attenuate"
    for value in (float("nan"), -.1, 1.1):
        with pytest.raises(ValueError):
            recovery_mode(value, .8)


def test_recovery_only_changes_sleep_receptors_and_leaves_load_and_replay_alone():
    from tools.probes.cycles.run import reduce_excitation

    ctx = dict(is_sleep_tick=True, scco_rate_scale=.1, scco_sleep_gains=((.4, .8),),
               vth_shift=1., zone_load=torch.tensor([.5]), zone_atp=torch.tensor([.77]))
    assert reduce_excitation(ctx, "phase") is ctx
    for mode in ("attenuate", "inhibit"):
        for bypass in (dict(ctx, is_sleep_tick=False), dict(ctx, scco_rate_scale=1.)):
            assert reduce_excitation(bypass, mode) is bypass
        out = reduce_excitation(ctx, mode)
        assert out["scco_sleep_gains"] == ((.1, .2),) and out["scco_rate_scale"] == .025
        assert out["zone_load"] is ctx["zone_load"] and out["zone_atp"] is ctx["zone_atp"]
        assert out["vth_shift"] == (1. if mode == "attenuate" else -5.)
    assert ctx["vth_shift"] == 1. and ctx["scco_rate_scale"] == .1
