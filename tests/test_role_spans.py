"""Contract tests for learning role alignment over variable length spans."""
from __future__ import annotations

import copy
import json

import pytest

from ziwago.cognition.language.role_alignment import align_spans, fit_span_alignment


# The fixed markers delimit three semantic slots. Slot contents are arbitrary
# spans, and their lengths may vary from one example to the next.
PAIRS = [
    ([5, 11, 12, 6, 21, 7, 31, 32, 99],
     [5, 21, 7, 31, 32, 8, 11, 12, 99]),
    ([5, 13, 6, 22, 23, 7, 33, 99],
     [5, 22, 23, 7, 33, 8, 13, 99]),
    ([5, 14, 15, 16, 6, 24, 7, 34, 35, 99],
     [5, 24, 7, 34, 35, 8, 14, 15, 16, 99]),
]


def test_learns_slot_permutation_and_generalizes_to_new_fillers_and_lengths():
    mapping = fit_span_alignment(PAIRS)

    # Alternate order is slot 2, slot 3, slot 1; none of these spans appeared
    # in training, and both slot widths differ from the examples.
    assert align_spans([5, 41, 42, 7, 51, 52, 53, 8, 61, 99], mapping) == [
        5, 61, 6, 41, 42, 7, 51, 52, 53, 99
    ]


def test_canonical_is_unchanged_and_question_tail_is_preserved():
    mapping = fit_span_alignment(PAIRS)
    canonical = [5, 71, 6, 81, 7, 91, 92, 99]
    tail = [301, 302, 303]

    assert align_spans(canonical + tail, mapping) == canonical + tail
    alternate = [5, 81, 7, 91, 92, 8, 71, 99] + tail
    assert align_spans(alternate, mapping) == canonical + tail


def test_unknown_construction_passes_through_unchanged():
    mapping = fit_span_alignment(PAIRS)
    unknown = [5, 71, 7, 81, 82, 88, 91, 92, 99, 301]

    assert align_spans(unknown, mapping) == unknown
    valid = [5, 71, 7, 81, 82, 8, 91, 92, 99, 301]
    assert align_spans(valid, mapping) == [5, 91, 92, 6, 71, 7, 81, 82, 99, 301]


def test_alignment_does_not_memorize_training_fillers():
    mapping = fit_span_alignment(PAIRS)
    novel = [5, 901, 902, 7, 903, 8, 904, 905, 906, 99]

    assert align_spans(novel, mapping) == [5, 904, 905, 906, 6, 901, 902, 7, 903, 99]


def test_training_inputs_are_not_mutated():
    pairs = copy.deepcopy(PAIRS)
    before = copy.deepcopy(pairs)

    fit_span_alignment(pairs)

    assert pairs == before


def test_mapping_json_round_trip():
    mapping = fit_span_alignment(PAIRS)
    restored = json.loads(json.dumps(mapping))
    alt = [5, 501, 502, 7, 601, 8, 701, 99, 801, 802]

    assert align_spans(alt, restored) == [5, 701, 6, 501, 502, 7, 601, 99, 801, 802]


def test_ambiguous_input_separators_are_not_reordered():
    mapping = fit_span_alignment(PAIRS)
    # A slot delimiter occurs inside a filler span, so the role boundaries
    # cannot be located uniquely in this input.
    ambiguous = [5, 701, 6, 702, 7, 703, 8, 704, 6, 99, 301]

    assert align_spans(ambiguous, mapping) == ambiguous


def test_ambiguous_training_separators_are_rejected():
    pairs = [
        ([5, 11, 6, 21, 7, 31, 99], [5, 21, 7, 31, 8, 11, 99]),
        # Marker 6 also occurs as slot content; the boundaries do not identify
        # a unique stable segmentation across these observations.
        ([5, 12, 6, 22, 6, 7, 32, 99], [5, 22, 6, 7, 32, 8, 12, 99]),
    ]

    with pytest.raises(ValueError):
        fit_span_alignment(pairs)


def test_unpaired_examples_are_rejected():
    with pytest.raises(ValueError):
        fit_span_alignment(PAIRS + [([5, 17, 6, 27, 7, 37, 99], [])])


def test_local_pool_preserves_neighbouring_names_predicate_and_full_question():
    import torch
    from ziwago.cognition.language.role_alignment import align_span_vectors, fit_span_widths
    maps=[fit_span_alignment(PAIRS)]
    widths=fit_span_widths([[5,11,12,6,21,7,31,32,99,77]],maps)
    assert widths==[[2,1,2]]
    ids=[5,41,42,6,50,51,52,7,61,62,99,77,78]
    vectors=torch.arange(1.,1+len(ids)*4).reshape(-1,4)
    out=align_span_vectors(ids,vectors,maps,widths)
    torch.testing.assert_close(out[:4],vectors[:4])
    torch.testing.assert_close(out[4],vectors[4:7].mean(0))
    torch.testing.assert_close(out[5:],vectors[7:])
    with pytest.raises(ValueError):
        fit_span_widths([ids,PAIRS[0][0]],maps)


def test_multiple_matching_roles_do_not_choose_a_first_match():
    from ziwago.cognition.language.role_alignment import transport_event
    m=fit_span_alignment(PAIRS)
    alt=PAIRS[1][1]
    other=dict(m,slots=[0,1,2])
    assert transport_event(alt,[m,other])==transport_event(alt,[other,m])==alt


def test_invalid_widths_cannot_reallocate_a_large_tensor_from_a_bad_profile():
    import torch
    from ziwago.cognition.language.query_preparation import validate_phase_map
    with pytest.raises(ValueError,match="widths"):
        validate_phase_map(dict(center=torch.zeros(12,64,dtype=torch.float64),
                                rms=torch.ones(12,dtype=torch.float64),
                                span_maps=[fit_span_alignment(PAIRS)],span_widths=[[1,9999999,2]]))

