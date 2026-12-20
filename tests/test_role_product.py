import pytest
import torch
import torch.nn.functional as F

from ziwago.cognition.language.role_product import fit_product, role_product


def _pairs():
    # Role differences are parallel to e0. Coordinate 1 varies independently
    # so the residual content survives removal of the product direction.
    pairs = torch.zeros(2, 2, 64, dtype=torch.float32)
    pairs[0, 0, :2] = torch.tensor([0.0, 1.0])
    pairs[0, 1, :2] = torch.tensor([2.0, 1.0])
    pairs[1, 0, :2] = torch.tensor([2.0, 3.0])
    pairs[1, 1, :2] = torch.tensor([4.0, 3.0])
    return pairs


def _expected(content, product):
    return F.normalize(torch.cat((content, product)), dim=0)


def test_fit_and_product_match_a_hand_computed_example():
    params = fit_product(_pairs())
    torch.testing.assert_close(params["center"], torch.tensor(
        [2.0, 2.0] + [0.0] * 62, dtype=torch.float64))
    expected_axis = torch.zeros(64,dtype=torch.float64)
    expected_axis[0] = 1
    torch.testing.assert_close(params["axis"], expected_axis)
    torch.testing.assert_close(params["scale"], torch.tensor(2**0.5,dtype=torch.float64))
    assert params["scale"].ndim == 0

    # u-center = 2*e0 + e1; amplitude=sqrt(2), content=e1.
    u = torch.zeros(64)
    u[:2] = torch.tensor([4.0, 3.0])
    content = torch.zeros(64)
    content[1] = 1
    product = torch.zeros(64)
    product[1] = 2**0.5
    torch.testing.assert_close(role_product(u, params), _expected(content, product))


def test_product_symmetry_and_controls_change_only_the_product_block():
    params = fit_product(_pairs())
    upper = torch.zeros(64)
    lower = torch.zeros(64)
    upper[:2] = torch.tensor([4.0, 3.0])
    lower[:2] = torch.tensor([0.0, 3.0])
    upper_code = role_product(upper, params)
    lower_code = role_product(lower, params)

    # Opposite role amplitudes with the same orthogonal content produce equal
    # content blocks and mirrored product blocks.
    torch.testing.assert_close(upper_code[:64], lower_code[:64])
    torch.testing.assert_close(upper_code[64:], -lower_code[64:])
    torch.testing.assert_close(
        role_product(upper, params, control="reverse"),
        torch.cat((upper_code[:64], -upper_code[64:])),
    )
    torch.testing.assert_close(
        role_product(upper, params, control="no-product"),
        _expected(upper_code[:64], torch.zeros(64)),
    )
    assert not torch.allclose(upper_code, role_product(upper, params, control="reverse"))
    assert not torch.allclose(upper_code, role_product(upper, params, control="no-product"))
    assert torch.equal(role_product(torch.zeros(64), params), torch.zeros(128))


def test_fit_is_invariant_to_pair_and_role_order():
    pairs = _pairs()
    native = fit_product(pairs)
    reversed_pairs = fit_product(pairs.flip(0))
    swapped_roles = fit_product(pairs.flip(1))
    for candidate in (reversed_pairs, swapped_roles):
        torch.testing.assert_close(candidate["center"], native["center"])
        torch.testing.assert_close(candidate["axis"], native["axis"])
        torch.testing.assert_close(candidate["scale"], native["scale"])


@pytest.mark.parametrize("bad", [
    torch.empty(0, 2, 64),
    torch.zeros(1, 2, 64),
    torch.zeros(2, 64),
    torch.zeros(2, 2, 63),
    torch.zeros(2, 2, 64, dtype=torch.int64),
])
def test_fit_rejects_empty_or_malformed_calibration(bad):
    with pytest.raises(ValueError):
        fit_product(bad)


def test_fit_rejects_nonfinite_and_degenerate_calibration():
    nonfinite = _pairs()
    nonfinite[0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        fit_product(nonfinite)

    degenerate = torch.ones(2, 2, 64)
    with pytest.raises(ValueError):
        fit_product(degenerate)


def test_role_product_rejects_invalid_input_and_control():
    params = fit_product(_pairs())
    with pytest.raises(ValueError):
        role_product(torch.zeros(63), params)
    invalid = torch.zeros(64)
    invalid[0] = float("nan")
    with pytest.raises(ValueError):
        role_product(invalid, params)
    with pytest.raises(ValueError):
        role_product(torch.zeros(64), params, control="unknown")


def test_product_only_at_onset_and_requires_serialized_calibration():
    from types import SimpleNamespace
    from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
    from tools.replay_voice_roles import Packet
    def loop(code):
        helper = SimpleNamespace(n_in=64, n_columns=2, neurons_per_column=128)
        receiver = CoincidenceLanguageLoop(helper)
        receiver.select_onset_code(code)
        receiver.ensure_tokens([10,11])
        return receiver
    a = loop("native")
    b = loop("role-product")
    b.role_basis = fit_product(_pairs())
    sp = torch.zeros(2,1,128)
    sp[0,0,1] = 1
    act = torch.zeros(1,128)
    act[0,3] = 0.5
    src = torch.full((1,128),-1,dtype=torch.long)
    src[0,3] = 0
    f = Packet(3, sp, act, src, torch.ones(2,1,64))
    out = SimpleNamespace(zone_event_frames=(f,),language_onset=True)
    x,y = a.cortical_features(out), b.cortical_features(out)
    assert torch.equal(x[:384],y[:384]) and torch.equal(x[512:],y[512:])
    assert torch.equal(y[384:512],role_product(x[:64],b.role_basis))
    out.language_onset = False
    assert torch.equal(a.cortical_features(out), b.cortical_features(out))
    state = b.export_state_dict()
    restored = loop("role-product")
    restored.load_state_dict(state)
    assert torch.equal(b.role_basis["axis"],restored.role_basis["axis"])
    with pytest.raises(ValueError):
        a.load_state_dict(state)
    with pytest.raises(ValueError):
        restored.load_state_dict({k:v for k,v in state.items() if k != "role_basis"})
    with pytest.raises(ValueError):
        restored.load_state_dict(dict(state,role_basis=dict(b.role_basis,scale=torch.tensor(0.0))))
