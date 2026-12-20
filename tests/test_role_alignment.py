"""Contract tests for example-learned role alignment between two forms."""
from __future__ import annotations

import copy
import json

import pytest

from ziwago.cognition.language.role_alignment import align_tokens, fit_alignment


# Each row is one episode in canonical and alternate order. The role fillers
# move with their semantic role; the predicate/form marker differs, while 7 is
# the shared event/question delimiter.
PAIRS = [
    ([11, 90, 21, 7], [21, 91, 11, 7]),
    ([12, 90, 22, 7], [22, 91, 12, 7]),
    ([13, 90, 23, 7], [23, 91, 13, 7]),
]


def test_learns_slot_permutation_and_generalizes_to_unseen_fillers():
    mapping = fit_alignment(PAIRS)

    # New combinations and unseen one-token fillers; no training name appears.
    assert align_tokens([42, 91, 31, 7], mapping) == [31, 90, 42, 7]
    assert align_tokens([55, 91, 64, 7], mapping) == [64, 90, 55, 7]


def test_preserves_question_suffix_exactly_after_event_delimiter():
    mapping = fit_alignment(PAIRS)
    question = [301, 302, 303, 304]
    source = [42, 91, 31, 7, *question]

    assert align_tokens(source, mapping) == [31, 90, 42, 7, *question]


def test_canonical_source_is_returned_unchanged():
    mapping = fit_alignment(PAIRS)
    canonical_with_question = [31, 90, 42, 7, 301, 302]

    assert align_tokens(canonical_with_question, mapping) == canonical_with_question


def test_unrecognized_form_and_incomplete_event_pass_through():
    mapping = fit_alignment(PAIRS)
    foreign = [31, 92, 42, 7, 301]
    incomplete = [31, 91, 7, 301]

    assert align_tokens(foreign, mapping) == foreign
    assert align_tokens(incomplete, mapping) == incomplete


def test_training_inputs_are_not_mutated():
    pairs = copy.deepcopy(PAIRS)
    before = copy.deepcopy(pairs)

    fit_alignment(pairs)

    assert pairs == before


def test_mapping_is_json_serializable_and_round_trips():
    mapping = fit_alignment(PAIRS)
    restored = json.loads(json.dumps(mapping))

    assert align_tokens([42, 91, 31, 7, 301], restored) == [31, 90, 42, 7, 301]


def test_mapping_does_not_memorize_training_filler_names():
    mapping = fit_alignment(PAIRS)
    unseen = [808, 91, 909, 7, 1001, 1002]

    assert align_tokens(unseen, mapping) == [909, 90, 808, 7, 1001, 1002]


def test_single_training_pair_is_rejected():
    with pytest.raises(ValueError):
        fit_alignment(PAIRS[:1])


def test_inconsistent_lengths_within_each_form_are_rejected():
    pairs = [
        ([11, 90, 21, 7], [21, 91, 11, 7]),
        ([12, 90, 22, 7, 8], [22, 91, 12, 7]),
    ]

    with pytest.raises(ValueError):
        fit_alignment(pairs)


def test_ambiguous_repeated_or_identical_columns_are_rejected():
    # Both filler columns have identical trajectories, so their role
    # correspondence cannot be inferred uniquely from covariance.
    pairs = [
        ([11, 90, 11, 7], [11, 91, 11, 7]),
        ([12, 90, 12, 7], [12, 91, 12, 7]),
    ]

    with pytest.raises(ValueError):
        fit_alignment(pairs)


def test_non_bijective_role_correspondence_is_rejected():
    # Two distinct canonical trajectories both appear to align to the same
    # alternate trajectory; no one-to-one role map exists.
    pairs = [
        ([11, 90, 21, 7], [31, 91, 11, 7]),
        ([12, 90, 22, 7], [32, 91, 12, 7]),
        ([13, 90, 23, 7], [33, 91, 13, 7]),
    ]

    with pytest.raises(ValueError):
        fit_alignment(pairs)


def test_requires_last_shared_token_as_event_delimiter():
    pairs = [
        ([11, 90, 21, 7], [21, 91, 11, 8]),
        ([12, 90, 22, 7], [22, 91, 12, 8]),
    ]

    with pytest.raises(ValueError):
        fit_alignment(pairs)


def test_shared_object_and_omitted_prefix_keep_the_current_input():
    m = fit_alignment([([1, a, 2, b, 3, 4], [1, b, 5, 3, 6, a, 4])
                       for a,b in [(11,12),(12,11),(13,14)]])
    assert m["permutation"] == [5,1]
    assert align_tokens([99,20,5,50,6,30,4,8], m) == [99,30,2,20,50,4,8]
    assert align_tokens([20,5,50,6,30,4,8], m) == [30,2,20,50,4,8]
    # Matching the event boundary alone is not sufficient.
    unusual = [20,5,50,77,30,4,8]
    assert align_tokens(unusual, m) == unusual


def test_map_cannot_contain_duplicate_slot_or_mutate_a_validated_profile():
    from ziwago.cognition.language.role_alignment import validate_alignment
    src = fit_alignment(PAIRS)
    m = validate_alignment(src)
    src["permutation"][:] = [0,0]
    assert m["permutation"] == [2,0]
    with pytest.raises(ValueError):
        validate_alignment(src)


def test_real_phase_transmission_only_binds_the_sensory_branch():
    import torch
    from ziwago.cognition.language.query_preparation import (
        fit_phase_map, validate_phase_map, prepare_ordered_residual_input)
    class Core:
        def encode_text(self, row):
            return row
        def get_vec64(self, t):
            return torch.eye(64)[t % 64]
    core = Core()
    phase = fit_phase_map(core, [r+[i+40] for i,(r,_) in enumerate(PAIRS)])
    bound = validate_phase_map(dict(phase,alignment=fit_alignment(PAIRS)))
    raw = [22,91,11,7,40]
    native = torch.arange(64,dtype=torch.float32)
    def transmit(x,state):
        return prepare_ordered_residual_input(core,x,native,phase=state)
    original,_ = transmit(raw,phase)
    aligned,report = transmit(raw,bound)
    expected,_ = transmit([11,90,22,7,40],phase)
    torch.testing.assert_close(aligned,expected,rtol=0,atol=0)
    assert not torch.equal(original,aligned)
    assert report["prompt_ids"] == raw and report["sensory_ids"] == [11,90,22,7,40]
    assert torch.equal(torch.from_numpy(report["native_pole"]), native)
    assert "alignment" not in phase
    inactive = fit_phase_map(core, [r+[i+40] for i,r in enumerate([[11,90,22,7],[11,90,23,7]])])
    with pytest.raises(ValueError,match="active sites"):
        validate_phase_map(dict(inactive,alignment=bound["alignment"]))
