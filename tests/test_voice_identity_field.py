import pytest
import torch

from ziwago.cognition.language.identity_field import calibrate, stage


def _crossed_data():
    """Two participant sites plus an independently varying question axis."""
    # Each row is a scene with two participant identities. The two frame
    # perspectives are role aligned, while the question cue changes across
    # paired observations and is deliberately separate from identity targets.
    pairs = [(4, 5), (5, 4), (6, 7), (7, 6), (4, 7), (7, 4)]
    frames = torch.zeros(len(pairs), 2, 4, 64, dtype=torch.float32)
    teachers = torch.zeros(len(pairs), 2, 64, dtype=torch.float32)
    for n, (left, right) in enumerate(pairs):
        # participant site 0 and site 1 encode the same names in either view
        frames[n, :, 0, left] = 1
        frames[n, :, 1, right] = 1
        frames[n, 0, 2, 20] = 1
        frames[n, 1, 2, 21] = 1
        frames[n, :, 3, 30 + (n % 2)] = 1
        teachers[n, 0, left] = 1
        teachers[n, 1, right] = 1
    return frames, teachers


def test_calibrated_field_switches_focus_and_second_for_new_pair():
    frames, teachers = _crossed_data()
    basis = calibrate(frames, teachers)
    # An unseen pairing of already observed names, with a switched question.
    vectors = torch.zeros(4, 64, dtype=torch.float32)
    vectors[0, 8] = 1
    vectors[1, 9] = 1
    vectors[2, 21] = 1
    vectors[3, 31] = 1
    strength = torch.tensor(1.0, dtype=torch.float32)
    focused, second = stage(vectors, shift=0, basis=basis, strength=strength)
    assert focused.shape == second.shape == (64,)
    assert torch.equal(focused,vectors[1])
    assert torch.equal(second,vectors[0])
    vectors[2]=frames[0,0,2]
    assert torch.equal(stage(vectors,0,basis,strength),vectors[:2])
    with_prefix=torch.cat((vectors[:1],vectors))
    assert torch.equal(stage(with_prefix,1,basis,strength),vectors[:2])


def test_permuting_participant_sites_permutates_staged_names():
    frames, teachers = _crossed_data()
    basis = calibrate(frames, teachers)
    swapped = frames.clone()
    swapped[:, :, [0, 1]] = frames[:, :, [1, 0]]
    swapped_basis = calibrate(swapped, teachers[:, :, :])
    vectors = frames[0, 0]
    a = stage(vectors, 0, basis, torch.tensor(1.0))
    b = stage(vectors, 0, swapped_basis, torch.tensor(1.0))
    assert not torch.allclose(a[0], b[0])


@pytest.mark.parametrize("shift,vectors", [
    (0, torch.ones(3, 64, dtype=torch.float32)),
    (-1, torch.ones(4, 64, dtype=torch.float32)),
])
def test_invalid_shift_or_short_input_returns_zero(shift, vectors):
    frames, teachers = _crossed_data()
    basis = calibrate(frames, teachers)
    result = stage(vectors, shift, basis, torch.tensor(1.0))
    assert result.shape == (2, 64)
    assert torch.count_nonzero(result) == 0


def test_zero_strength_returns_zero():
    frames, teachers = _crossed_data()
    basis = calibrate(frames, teachers)
    result = stage(frames[0, 0], 0, basis, torch.tensor(0.0))
    assert result.shape == (2, 64)
    assert torch.count_nonzero(result) == 0


def test_duplicate_participant_sites_are_rejected_as_ambiguous():
    frames, teachers = _crossed_data()
    frames[:, :, 1] = frames[:, :, 0]
    with pytest.raises(ValueError):
        calibrate(frames, teachers)
