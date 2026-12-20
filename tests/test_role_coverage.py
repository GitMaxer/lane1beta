"""Tests for the role-pair coverage diagnostic."""

import pytest

from tools.voice_role_coverage import coverage


def test_c4_reports_one_missing_direction_and_two_possible_repairs():
    vocabulary = ["A", "B", "C", "D"]
    pairs = [("A", "B"), ("B", "C"), ("C", "D"), ("D", "A")]

    result = coverage(vocabulary, pairs)

    assert result["rank"] == 3
    assert result["nullity"] == 1
    assert result["missing"] == [[1, -1, 1, -1]]
    assert result["augmenting"] == [("A", "C"), ("B", "D")]
    assert coverage(vocabulary, pairs + [("A", "C")])["rank"] == 4


def test_pair_and_vocabulary_order_and_repeated_pairs_do_not_change_results():
    vocabulary = ["A", "B", "C", "D"]
    pairs = [("A", "B"), ("B", "C"), ("C", "D"), ("D", "A")]

    baseline = coverage(vocabulary, pairs)
    reordered = coverage(list(reversed(vocabulary)), list(reversed(pairs)) + pairs)

    assert reordered["rank"] == baseline["rank"]
    assert reordered["nullity"] == baseline["nullity"]
    assert reordered["missing"] == baseline["missing"]
    assert reordered["augmenting"] == [("D","B"),("C","A")]
    assert coverage(vocabulary,[(b,a) for a,b in pairs]+pairs)==baseline


def test_disconnected_components_isolates_and_triangle():
    vocabulary = ["A", "B", "C", "D", "E", "F"]
    pairs = [("A", "B"), ("C", "D"), ("C", "E"), ("D", "E")]

    result = coverage(vocabulary, pairs)

    assert result["rank"] == 4
    assert result["nullity"] == 2
    # The triangle has full rank. The AB edge and the isolated F each
    # contribute one independent null vector.
    assert result["missing"] == [[1, -1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1]]
    assert result["augmenting"] == [("A", "C"), ("A", "D"), ("A", "E"), ("A", "F"),
                                  ("B", "C"), ("B", "D"), ("B", "E"), ("B", "F"),
                                  ("C","F"),("D","F"),("E","F")]


def test_all_four_vertex_graphs_against_matrix_rank():
    from itertools import combinations
    import numpy as np
    vocab = list(range(4))
    edges = list(combinations(vocab,2))
    def rank(pairs):
        mat = np.array([[int(k in p) for k in vocab] for p in pairs])
        return int(np.linalg.matrix_rank(mat)) if pairs else 0
    for mask in range(1<<len(edges)):
        pairs = [p for i,p in enumerate(edges) if mask & (1<<i)]
        result = coverage(vocab,pairs)
        expected = rank(pairs)
        assert result["rank"] == expected
        assert result["augmenting"] == [p for p in edges if rank(pairs+[p])>expected]


def test_continuously_updated_corpus_recomputes_coverage():
    vocabulary = ["A", "B", "C", "D"]
    corpus = [("A", "B"), ("B", "C")]
    first = coverage(vocabulary, corpus)

    corpus.extend([("C", "D"), ("D", "A")])
    updated = coverage(vocabulary, corpus)

    assert first["rank"] == 2
    assert first["nullity"] == 2
    assert updated["rank"] == 3
    assert updated["nullity"] == 1


@pytest.mark.parametrize(
    ("vocabulary", "pairs"),
    [
        (["A", "B"], [("A", "missing")]),
        (["A", "B"], [("A", "A")]),
        (["A", "A"], []),
        ([], []),
    ],
)
def test_invalid_vocabulary_or_pairs_raise_value_error(vocabulary, pairs):
    with pytest.raises(ValueError):
        coverage(vocabulary, pairs)
