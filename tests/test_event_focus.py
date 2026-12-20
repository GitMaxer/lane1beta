import pytest
import torch

from ziwago.cognition.language.event_focus import (
    fit_focus,
    focus_product,
    validate_focus,
)


def _pairs(seed=17, n=12):
    g = torch.Generator().manual_seed(seed)
    center = torch.randn(64, generator=g)
    direction = torch.randn(64, generator=g)
    direction /= direction.norm()
    rows = []
    for _ in range(n):
        content = torch.randn(64, generator=g)
        content -= torch.dot(content, direction) * direction
        content /= content.norm()
        a = center + content + 0.35 * direction
        b = center + content - 0.35 * direction
        rows.append(torch.stack((a / a.norm(), b / b.norm())))
    return torch.stack(rows)


def test_fit_shapes_dtype_device_and_pair_order_invariance():
    pairs = _pairs()
    params = fit_focus(pairs, ridge=0.1)
    assert set(params) == {"center", "reader", "suppress"}
    assert params["center"].shape == params["reader"].shape == (64,)
    assert params["suppress"].shape == (64, 64)
    assert all(v.dtype == torch.float64 and v.device.type == "cpu" for v in params.values())
    permuted = fit_focus(pairs[torch.randperm(len(pairs))], ridge=0.1)
    for key in params:
        torch.testing.assert_close(params[key], permuted[key], rtol=1e-10, atol=1e-10)


def test_swapping_perspectives_reverses_reader_but_preserves_even_model():
    pairs = _pairs()
    forward = fit_focus(pairs, ridge=0.1)
    backward = fit_focus(pairs.flip(1), ridge=0.1)
    torch.testing.assert_close(forward["center"], backward["center"], rtol=1e-7, atol=1e-7)
    torch.testing.assert_close(forward["reader"], -backward["reader"], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(forward["suppress"], backward["suppress"], rtol=1e-6, atol=1e-6)


def test_product_controls_preserve_content_and_zero_input():
    params = fit_focus(_pairs(), ridge=0.1)
    u = torch.randn(64, dtype=torch.float32)
    intact = focus_product(u, params)
    reverse = focus_product(u, params, control="reverse")
    none = focus_product(u, params, control="no-product")
    assert intact.shape == (128,) and intact.dtype == u.dtype
    torch.testing.assert_close(reverse[:64], intact[:64])
    torch.testing.assert_close(reverse[64:], -intact[64:])
    torch.testing.assert_close(none[:64], intact[:64])
    torch.testing.assert_close(none[64:], torch.zeros_like(none[64:]))
    torch.testing.assert_close(focus_product(torch.zeros_like(u), params), torch.zeros(128))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_fit_rejects_nonfinite_inputs(bad):
    pairs = _pairs()
    pairs[0, 0, 0] = bad
    with pytest.raises((ValueError, TypeError)):
        fit_focus(pairs, ridge=0.1)


def test_fit_rejects_degenerate_pairs_and_invalid_ridge():
    pairs = _pairs()
    with pytest.raises((ValueError, TypeError)):
        fit_focus(pairs[:1], ridge=0.1)
    identical = pairs[:2].clone()
    identical[:, 1] = identical[:, 0]
    with pytest.raises((ValueError, RuntimeError)):
        fit_focus(identical, ridge=0.1)
    with pytest.raises((ValueError, TypeError)):
        fit_focus(pairs, ridge=0.0)


def test_validation_and_product_do_not_mutate_or_alias_parameters():
    params = fit_focus(_pairs(), ridge=0.1)
    before = {k: v.clone() for k, v in params.items()}
    validate_focus(params)
    result = focus_product(torch.randn(64), params)
    result.zero_()
    for key in params:
        torch.testing.assert_close(params[key], before[key])
    copied = {k: v.clone() for k, v in params.items()}
    copied["reader"][0] += 1
    assert not torch.equal(copied["reader"], params["reader"])
    for invalid in ({**params, "reader": params["reader"][:-1]},
                    {**params, "reader": torch.full((64,), float("nan"))}):
        with pytest.raises((ValueError, TypeError)):
            validate_focus(invalid)


def test_fitted_signal_generalizes_to_unseen_synthetic_pairs():
    train, heldout = _pairs(seed=21, n=28).split((20, 8))
    params = fit_focus(train, ridge=0.01)
    for pair in heldout:
        positive = focus_product(pair[0], params)
        negative = focus_product(pair[1], params)
        assert positive[:64].dot(positive[64:]) > 0
        assert negative[:64].dot(negative[64:]) < 0
        assert positive[:64].dot(negative[:64]) > 0


def test_shared_and_signed_solutions_are_paired_local_ridge():
    pairs = _pairs().double()
    params = fit_focus(pairs, ridge=0.01)
    z = pairs.flatten(0, 1) - pairs.mean((0, 1))
    target = torch.cat((torch.tensor([[1.], [-1.]]).repeat(len(pairs), 1),
                        (pairs - pairs.mean(1, keepdim=True)).flatten(0, 1)), 1)
    oracle = torch.linalg.solve(z.T @ z + .01 * torch.eye(64, dtype=z.dtype), z.T @ target)
    torch.testing.assert_close(params["reader"], oracle[:, 0])
    torch.testing.assert_close(params["suppress"], oracle[:, 1:])
