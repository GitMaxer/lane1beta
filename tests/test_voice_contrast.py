"""Contracts for row-local contrast memory and calibrated sensory transfer."""

import pytest
import torch
import torch.nn.functional as F

from ziwago.cognition.language.contrast_memory import ContrastMemory


def _bank(rows=2, width=4):
    values = torch.eye(width, dtype=torch.float32)[:rows].contiguous()
    return values


def _contrast(row=0, known="the Mira red moon", mistaken="the Mira blue moon",
              sensory=None):
    if sensory is None:
        sensory = torch.tensor([0.0, 1.0, 0.0, 0.0])
    return (row, known, mistaken, sensory)


def _memory():
    bank = _bank()
    return bank, ContrastMemory.fit(bank, [_contrast()])


def test_extend_preserves_owner_isolation_and_rejects_replacement():
    bank, existing = _memory()
    extra = ContrastMemory.fit(bank, [_contrast(1, "bees make", "ants make")],
                               bind_context=True)
    combined = existing.extend(bank, extra)
    assert set(combined.rows) == {0, 1}
    assert set(existing.rows) == {0}
    assert combined.rows[1]["context"] == extra.rows[1]["context"]
    with pytest.raises(ValueError, match="Repeated"):
        combined.extend(bank, existing)
    changed = bank.clone()
    changed[0].zero_()
    with pytest.raises(ValueError, match="changed"):
        existing.extend(changed, extra)
    combined.rows[0]["drive"].zero_()
    assert existing.rows[0]["drive"].norm() == 1


def test_exact_support_preserves_pole_and_normalized_casefolded_nfc_matches():
    bank, memory = _memory()
    pole = bank[0]
    # The combining accent is normalized to NFC and casefolded before matching.
    memory = ContrastMemory.fit(bank, [
        _contrast(known="CAFÉ RED moon", mistaken="cafe\u0301 blue moon")
    ])

    result, report = memory.transmit(0, "cafe\u0301 red moon", pole)

    assert torch.equal(result, pole)
    assert report["missing"] == pytest.approx(0.0)
    assert type(report["missing"]) is float
    assert report["calibrated"] is True


def test_unseen_names_and_rephrased_prompts_transfer_by_distinctive_word():
    bank, memory = _memory()
    pole = bank[0]

    transferred, report = memory.transmit(0, "Nova speaks softly of RED", pole)

    assert report["calibrated"] is True
    assert report["missing"] == pytest.approx(0.0)
    assert torch.equal(transferred, pole)


def test_partial_support_reports_missing_fraction_and_moves_toward_sensory_centroid():
    bank = _bank()
    memory = ContrastMemory.fit(bank, [
        _contrast(known="red warm moon", mistaken="blue cold moon",
                  sensory=torch.tensor([0.0, 1.0, 1.0, 0.0]))
    ])
    pole = bank[0]

    result, report = memory.transmit(0, "the red moon rises", pole)

    assert report["missing"] == pytest.approx(0.5)
    assert report["calibrated"] is True
    assert torch.linalg.vector_norm(result).item() == pytest.approx(1.0)
    assert torch.dot(result, F.normalize(torch.tensor([0.0, 1.0, 1.0, 0.0]), dim=0)) > 0
    assert result[0] > 0


def test_calibrations_are_row_local_and_calls_do_not_leak_state():
    bank = _bank()
    memory = ContrastMemory.fit(bank, [
        _contrast(0, known="red Mira", mistaken="blue Mira",
                  sensory=torch.tensor([0.0, 1.0, 0.0, 0.0])),
        _contrast(1, known="green Nova", mistaken="yellow Nova",
                  sensory=torch.tensor([0.0, 0.0, 0.0, 1.0])),
    ])
    pole0, pole1 = bank[0], bank[1]

    first, first_report = memory.transmit(0, "red Mira", pole0)
    second, second_report = memory.transmit(1, "green Nova", pole1)
    again, again_report = memory.transmit(0, "red Mira", pole0)
    sentinel, sentinel_report = memory.transmit(-1, "red Mira", pole0)

    torch.testing.assert_close(first, again)
    assert first_report == again_report
    assert not torch.equal(first, second)
    assert first_report["calibrated"] is True
    assert second_report["calibrated"] is True
    assert torch.equal(sentinel, pole0)
    assert sentinel_report["calibrated"] is False


def test_state_restore_preserves_behavior_allows_tail_append_and_protects_trained_rows():
    bank, memory = _memory()
    pole = bank[0]
    before, _ = memory.transmit(0, "Mira red", pole)
    state = memory.state_dict()

    restored = ContrastMemory.restore(bank, state)
    after, _ = restored.transmit(0, "Mira red", pole)
    torch.testing.assert_close(after, before)

    appended = torch.cat((bank, F.normalize(torch.tensor([[1.0, 1.0, 1.0, 1.0]]), dim=1)))
    tail_restored = ContrastMemory.restore(appended, state)
    appended_pole = appended[2]
    tail_out, tail_report = tail_restored.transmit(2, "Mira red", appended_pole)
    assert torch.equal(tail_out, appended_pole)
    assert tail_report["calibrated"] is False

    modified = bank.clone()
    modified[0] = torch.tensor([0.0, 0.0, 1.0, 0.0])
    with pytest.raises(ValueError):
        ContrastMemory.restore(modified, state)


def test_missing_all_features_mixes_normalized_sum_of_row_negative_stimuli():
    bank = _bank()
    sensory_a = torch.tensor([0.0, 1.0, 0.0, 0.0])
    sensory_b = torch.tensor([0.0, 0.0, 1.0, 0.0])
    memory = ContrastMemory.fit(bank, [
        _contrast(0, "red moon", "blue moon", sensory_a),
        _contrast(0, "warm moon", "cold moon", sensory_b),
    ])
    pole = bank[0]

    result, report = memory.transmit(0, "Nova speaks softly", pole)

    centroid = F.normalize(F.normalize(sensory_a, dim=0) +
                           F.normalize(sensory_b, dim=0), dim=0)
    assert report["missing"] == pytest.approx(1.0)
    assert report["calibrated"] is True
    torch.testing.assert_close(result, centroid)
    assert not torch.equal(result, pole)


def test_incompatible_pole_for_calibrated_row_is_rejected():
    bank, memory = _memory()

    with pytest.raises(ValueError, match="pole|row|bank"):
        memory.transmit(0, "Mira red", bank[1])


@pytest.mark.parametrize("contrast", [
    _contrast(known="", mistaken="blue moon"),
    _contrast(known="red moon", mistaken="red moon"),
    _contrast(known="red green moon", mistaken="moon"),
    _contrast(known="moon", mistaken="red green moon"),
    _contrast(known="red moon", mistaken="blue moon", sensory=torch.zeros(4)),
    _contrast(known="red moon", mistaken="blue moon",
              sensory=torch.tensor([float("nan"), 0.0, 0.0, 0.0])),
    _contrast(known="red moon", mistaken=""),
    _contrast(row=2, known="red moon", mistaken="blue moon"),
])
def test_invalid_or_non_discriminative_contrasts_are_rejected(contrast):
    with pytest.raises(ValueError):
        ContrastMemory.fit(_bank(), [contrast])


def test_empty_calibration_set_is_rejected():
    with pytest.raises(ValueError):
        ContrastMemory.fit(_bank(), [])
