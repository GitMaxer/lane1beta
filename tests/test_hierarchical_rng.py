from types import SimpleNamespace
import hashlib

import pytest
import torch

from ziwago.core.local_rng import configure_noise_stream, derive_noise_seed, generator_for, randn_like


def test_versioned_encoding():
    payload = b"ziwago/noise-seed/v1\x00" + (42).to_bytes(8, "big")
    for part in (b"cortex", b"noise"):
        payload += len(part).to_bytes(8, "big") + part
    assert derive_noise_seed(42, "cortex", "noise") == int.from_bytes(
        hashlib.sha256(payload).digest()[:8], "big")


def test_path_separation():
    assert derive_noise_seed(42, "ab", "c") != derive_noise_seed(42, "a", "bc")
    assert derive_noise_seed(42, "cortex") != derive_noise_seed(42, "memory")


def test_replay_and_global_rng_isolation():
    a, b = SimpleNamespace(), SimpleNamespace()
    configure_noise_stream(a, 42, "cortex")
    configure_noise_stream(b, 42, "cortex")
    global_state = torch.random.get_rng_state().clone()
    ref = torch.zeros(16)
    assert torch.equal(randn_like(ref, a), randn_like(ref, b))
    stream = generator_for(a, "cpu")
    state = stream.get_state().clone()
    expected = randn_like(ref, a)
    stream.set_state(state)
    assert torch.equal(expected, randn_like(ref, a))
    assert torch.equal(global_state, torch.random.get_rng_state())
    with pytest.raises(RuntimeError):
        configure_noise_stream(a, 43, "cortex")


def test_legacy_unchanged():
    owner = SimpleNamespace(_noise_seed=123)
    expected = torch.randn(16, generator=torch.Generator().manual_seed(123))
    assert torch.equal(randn_like(torch.zeros(16), owner), expected)
    assert generator_for(SimpleNamespace(), "cpu") is None


@pytest.mark.parametrize("seed,path", [(-1, ("x",)), (2**64, ("x",)), (True, ("x",)), (1, ()), (1, ("",))])
def test_invalid_inputs(seed, path):
    with pytest.raises(ValueError):
        derive_noise_seed(seed, *path)
