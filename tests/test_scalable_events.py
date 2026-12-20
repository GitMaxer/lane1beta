"""Batch/sequence equivalence for event feature encoding."""

from types import SimpleNamespace

import pytest
import torch

from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.cognition.language.scalable_events import encode


def _loop(seed):
    moe = SimpleNamespace(n_columns=2, neurons_per_column=128, n_in=64)
    return CoincidenceLanguageLoop(moe, seed=seed)


def _inputs(batch=3, ticks=3):
    g = torch.Generator().manual_seed(812 + ticks)
    activity = torch.rand(batch, ticks, 128, generator=g)
    sources = torch.full((batch, ticks, 128), -1, dtype=torch.long)
    spikes = torch.zeros(batch, ticks, 2, 128)
    for b in range(batch):
        for t in range(ticks):
            zone = (b + t) % 2
            lo, hi = zone * 64, (zone + 1) * 64
            sources[b, t, lo:lo + 12] = zone
            spikes[b, t, zone, lo:lo + 12] = 1
    afferents = torch.randn(batch, ticks, 2, 64, generator=g)
    previous = torch.randn(batch, 64, generator=g)
    onset = torch.tensor([True, False, True])[:batch]
    return activity, sources, afferents, spikes, previous, onset


def _frames(a, s, f, z, b):
    return tuple(SimpleNamespace(
        tick_id=t, mesh_activity=a[b, t:t+1], mesh_final_source=s[b, t:t+1],
        zone_afferents=f[b, t].unsqueeze(1), spikes_by_zone=z[b, t:t+1].transpose(0, 1),
    ) for t in range(a.shape[1]))


@pytest.mark.parametrize("ticks", [1, 3, 7])
@pytest.mark.parametrize("product", [False, True])
def test_batch_matches_independent_sequential_loops(ticks,product):
    a, s, f, z, prev, onset = _inputs(ticks=ticks)
    loops = [_loop(100) for _ in range(3)]
    for loop, history in zip(loops, prev):
        if product:
            from ziwago.cognition.language.role_product import fit_product
            loop.select_onset_code("role-product")
            loop.role_basis = fit_product(torch.randn(5,2,64,generator=torch.Generator().manual_seed(74)))
        loop.last_features[64:128].copy_(history)
    features, fresh = encode(loops[0], a, s, f, z, prev, onset)
    assert features.shape == (3, 516) and fresh.shape == (3,)
    assert fresh.dtype == torch.bool
    for b, loop in enumerate(loops):
        out = SimpleNamespace(zone_event_frames=_frames(a, s, f, z, b),
                              language_onset=bool(onset[b]))
        loop.ensure_tokens([3,5])
        loop.predict(out,[3,5])
        expected = loop.last_features
        torch.testing.assert_close(features[b], expected)
        assert bool(fresh[b]) == bool(loop.last_spike_nonzero)


def test_silence_has_no_fresh_event_and_no_winner_is_valid():
    a, s, f, z, prev, onset = _inputs()
    z.zero_()
    s.fill_(-1)
    features, fresh = encode(_loop(8), a, s, f, z, prev, onset)
    assert not fresh.any()
    assert torch.count_nonzero(features) == 0


def test_batch_permutation_preserves_per_stream_outputs():
    a, s, f, z, prev, onset = _inputs()
    baseline, mask = encode(_loop(55), a, s, f, z, prev, onset)
    order = torch.tensor([2, 0, 1])
    shuffled, shuffled_mask = encode(_loop(55), a[order], s[order], f[order],
                                    z[order], prev[order], onset[order])
    torch.testing.assert_close(shuffled, baseline[order])
    assert torch.equal(shuffled_mask, mask[order])


def test_winner_without_same_tick_zone_spike_is_rejected():
    a, s, f, z, prev, onset = _inputs()
    z[0, 0].zero_()
    with pytest.raises(ValueError):
        encode(_loop(4), a, s, f, z, prev, onset)
