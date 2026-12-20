import numpy as np
import pytest
import torch

from ziwago.cognition.language.query_preparation import (
    fit_phase_map,
    phase_innovations,
    validate_phase_map,
)


class _OneHotCore:
    def __init__(self, examples):
        self.examples = examples
        self.rows = {f"p{i}": row for i, row in enumerate(examples)}
        self.vectors = {}

    def encode_text(self, prompt):
        return self.rows[prompt]

    def get_vec64(self, token_id):
        if token_id not in self.vectors:
            vector = torch.zeros(64, dtype=torch.float32)
            vector[token_id] = 1.0
            self.vectors[token_id] = vector
        return self.vectors[token_id]


def _e(index):
    value = np.zeros(64, dtype=float)
    value[index] = 1.0
    return value


def _phase():
    # Position zero is invariant; positions one and two vary across
    # calibration examples, so both carry measurable sensory variation.
    core = _OneHotCore([
        [0, 1, 2],
        [0, 3, 4],
        [0, 5, 6],
    ])
    return fit_phase_map(core, ["p0", "p1", "p2"])


def test_fit_phase_map_learns_equal_length_64d_input_reference():
    phase = _phase()

    checked = validate_phase_map(phase)
    assert checked["center"].shape == (3, 64)
    assert checked["rms"].shape == (3,)
    assert phase["center"].dtype == torch.float64
    assert phase["rms"][0].item() == 0.0
    assert phase["rms"][1].item() > 0.0


def test_phase_innovations_detects_a_global_one_token_shift():
    phase = _phase()
    # The first input token is an extra leading token. Remaining sites align
    # one position later with the learned sensory sequence.
    innovations, shift = phase_innovations(
        [_e(7), _e(0), _e(1), _e(2)], phase)

    assert shift == 1
    assert innovations.shape == (3, 64)
    assert np.linalg.norm(innovations[1:]) > 0.0


def test_invariant_site_substitution_does_not_change_ordered_innovation():
    phase = _phase()
    original, shift_a = phase_innovations([_e(0), _e(1), _e(2)], phase)
    replaced, shift_b = phase_innovations([_e(7), _e(1), _e(2)], phase)

    assert shift_a == shift_b == 0
    assert np.array_equal(original, replaced)


def test_swapping_variable_site_fillers_changes_ordered_innovation():
    phase = _phase()
    forward, shift_a = phase_innovations([_e(0), _e(1), _e(4)], phase)
    swapped, shift_b = phase_innovations([_e(0), _e(4), _e(1)], phase)

    assert shift_a == shift_b == 0
    assert not np.allclose(forward, swapped)


def test_phase_map_rejects_bad_width_and_uninformative_constant_map():
    bad_width = {"center": torch.zeros((2, 32), dtype=torch.float64),
                 "rms": torch.zeros(2, dtype=torch.float64)}
    constant = {"center": torch.zeros((2, 64), dtype=torch.float64),
                "rms": torch.zeros(2, dtype=torch.float64)}

    with pytest.raises(ValueError, match="Invalid or uninformative"):
        validate_phase_map(bad_width)
    with pytest.raises(ValueError, match="Invalid or uninformative"):
        validate_phase_map(constant)


def test_phase_map_requires_equally_long_input_sequences():
    core = _OneHotCore([[1, 2], [1]])
    with pytest.raises(ValueError, match="equal-length"):
        fit_phase_map(core, ["p0", "p1"])


def test_profile_ignores_no_missing_phase_calibration():
    from tools.voice_contrast import calibrate
    with pytest.raises(ValueError, match="native query"):
        calibrate(None, {"cfg": {"query_preparation_mode": "phase"}}, [])
    with pytest.raises(ValueError, match="Missing sensory"):
        validate_phase_map(None)


def test_reversal_paraphrases_preserve_target_and_use_new_prompts():
    import json
    from pathlib import Path
    from tools.check_voice_role_transfer import blocks, new_blocks
    cases = json.loads((Path(__file__).parents[1]/"tools"/"voice_role_crossed.json").read_text())
    old = blocks(cases)
    new = new_blocks(cases)
    prompts = {p for rows in new.values() for p, _ in rows}
    assert len(prompts) == 24
    assert prompts.isdisjoint(r["prompt"] for r in cases)
    assert prompts.isdisjoint(p for rows in old.values() for p,_ in rows)
    for prompt, answer in new["reverse_construction"]:
        statement, question = prompt.split(". ")
        words = statement.split()
        assert answer == (words[1] if "received" in question else words[-1]) + "."

