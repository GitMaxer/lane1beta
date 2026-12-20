"""Targeted regressions for the neuron/SDR/synapse audit."""
from __future__ import annotations

import math

import pytest
import torch

from ziwago.config import USSynapseCfg
from ziwago.core.sdr import MorphoSemanticCorticalEncoder
from ziwago.core.synapse import GenesisSynapse


def _small_synapse() -> GenesisSynapse:
    return GenesisSynapse(3, 2, cfg=USSynapseCfg(density=1.0), seed=13)


def test_synapse_learn_accepts_unbatched_feature_vectors():
    synapse = _small_synapse()
    result = synapse.learn(
        error=torch.tensor([0.25, -0.1]),
        s_pre=torch.tensor([1.0, 0.0, 1.0]),
        s_post=torch.tensor([1.0, 0.0]),
        f_mod=1.0,
        dt=1.0,
    )

    assert result.ltp_mask.shape == (3,)
    assert torch.isfinite(synapse.w_slow).all()


def test_synapse_trace_decay_stays_positive_for_long_elapsed_time():
    synapse = _small_synapse()
    synapse.z_pre.fill_(1.0)
    synapse.z_post.fill_(1.0)

    synapse.update_traces(torch.zeros(3), torch.zeros(2), dt=50.0)

    expected = math.exp(-50.0 / synapse.cfg.tau_x)
    torch.testing.assert_close(synapse.z_pre, torch.full_like(synapse.z_pre, expected))
    torch.testing.assert_close(synapse.z_post, torch.full_like(synapse.z_post, expected))


def test_synapse_elapsed_time_rejects_negative_and_nonfinite_values():
    synapse = _small_synapse()
    for dt in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="dt"):
            synapse.advance_time(dt=dt)


def test_morphological_sdr_cache_does_not_expose_mutable_storage():
    encoder = MorphoSemanticCorticalEncoder(
        vocab_size=64,
        n_sdr=64,
        n_modules=8,
        active_per_module=1,
        d_out=8,
        seed=5,
    )
    expected = encoder.encode_word("walking", token_id=17, role_id=3).clone()
    caller_copy = encoder.encode_word("walking", token_id=17, role_id=3)
    caller_copy.zero_()

    retrieved = encoder.encode_word("walking", token_id=17, role_id=3)

    torch.testing.assert_close(retrieved, expected)
    assert float(retrieved.sum()) > 0.0
