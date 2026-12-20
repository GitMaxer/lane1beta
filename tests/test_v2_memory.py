"""Native v2 memory contracts. No legacy organism, external corpus, or FAISS."""
from dataclasses import FrozenInstanceError, replace
import io
import json
import math

import numpy as np
import pytest

from ziwago.v2_spec.config import Config
from ziwago.v2_spec.memory import IVFPQ, Memory, Record
from ziwago.v2_spec.state import Token


def direction(*values):
    result = np.zeros(128, dtype=np.float64)
    result[:len(values)] = values
    length = np.linalg.norm(result)
    return result / length if length else result


def record(word="word", *, concept=0, role="MOD", boundary="NONE", document=0, position=0):
    return Record(Token(word, word.lower(), "NOUN", "nsubj", 7, "SUBJ", "NN"),
                  role, concept, boundary, document=document, position=position)


def unique_records(n):
    return [record(f"w{i}", concept=i % 256, document=i) for i in range(n)]


def assert_distributions(fields):
    assert isinstance(fields, tuple) and len(fields) == 4
    for field in fields:
        assert isinstance(field, dict) and field
        assert all(math.isfinite(p) and p >= 0 for p in field.values())
        assert math.fsum(field.values()) == pytest.approx(1.0, abs=1e-14)


def nearest_node_lexsort_reference(memory, query, ids=None):
    ids = np.arange(len(memory.nodes)) if ids is None else np.asarray(ids, dtype=np.int64)
    similarities = np.clip(memory.S.prototypes[ids] @ query, -1.0, 1.0)
    winner = np.lexsort((memory.S.first_records[ids], -similarities))[0]
    return int(ids[winner]), float(similarities[winner])


@pytest.fixture
def small_memory():
    rng = np.random.default_rng(210)
    return Memory(rng.normal(size=(40, 128)), unique_records(40), Config())


@pytest.fixture
def chain_memory():
    # Close enough for agreement, NOT close enough for approximate node merging.
    a, b, c = direction(1), direction(.95, math.sqrt(1 - .95 ** 2)), direction(-1)
    keys, records = [], []
    for doc in range(5):
        keys.extend((a, b, c))
        records.extend((record("cue", role="SUBJ", document=doc, position=0),
                        record("follow", concept=1, role="PRED", document=doc, position=1),
                        record("EOS", concept=257, role="EOS", boundary="EOS", document=doc, position=2)))
    return Memory(keys, records, Config())


def test_frozen_record_defaults_and_context_free_lexical_tokens():
    gold = record("Who", concept=3)
    memory = Memory([direction(1)], [gold], Config())
    assert (gold.state, gold.depth, gold.action, gold.document, gold.position) == ("START", 0, "SWAP", 0, 0)
    with pytest.raises(FrozenInstanceError):
        gold.depth = 1
    assert isinstance(memory.records, tuple) and memory.records == (gold,)
    assert memory.E.records is memory.records and memory.E.keys is memory.keys
    assert memory.records[0].token.head == 7
    token = memory.retrieve(direction(1)).tokens["Who"]
    assert (token.text, token.lemma, token.upos, token.xpos) == ("Who", "who", "NOUN", "NN")
    assert (token.head, token.deprel, token.role) == (0, "dep", "MOD")
    with pytest.raises(TypeError):
        memory.tokens["Who"] = gold.token


def test_normalization_zero_keys_exponential_votes_and_earlier_record_ties():
    keys = np.stack((direction(1) * 12, direction(1) * 2, direction(-1), direction(0)))
    memory = Memory(keys, [record("z-first"), record("a-second", concept=1),
                           record("other", concept=2), record("zero", concept=3)], Config())
    keys[:] = 0
    np.testing.assert_allclose(np.linalg.norm(memory.keys, axis=1), [1, 1, 1, 0])
    exact, scores = memory.exact_neighbors(direction(1) * 3)
    np.testing.assert_array_equal(exact, [0, 1, 3, 2])
    np.testing.assert_allclose(scores, [1, 1, 0, -1])
    result = memory.retrieve(direction(1))
    assert result.prediction[0] == "z-first"
    assert result.probabilities[0]["z-first"] == pytest.approx(result.probabilities[0]["a-second"])
    assert result.p_e[0]["zero"] / result.p_e[0]["z-first"] == pytest.approx(math.exp(-10))
    assert result.p_e[0]["other"] / result.p_e[0]["z-first"] == pytest.approx(math.exp(-20))
    for neighbors in (memory.exact_neighbors, memory.index_neighbors):
        ids, similarities = neighbors(direction(0), k=99)
        np.testing.assert_array_equal(ids, [0, 1, 2, 3])
        np.testing.assert_array_equal(similarities, np.zeros(4))
    assert_distributions(result.probabilities)
    assert not result.indices.flags.writeable and not result.similarities.flags.writeable
    huge = np.zeros(128)
    huge[:2] = [1e308, -1e308]
    tiny = np.zeros(128)
    tiny[:2] = [1e-320, -1e-320]
    extreme = Memory([huge, tiny], [record("big"), record("small")], Config())
    np.testing.assert_allclose(extreme.keys, [direction(1, -1), direction(1, -1)])
    assert np.isfinite(extreme.retrieve(huge).similarities).all()


@pytest.mark.parametrize("count", [1, 2, 9])
def test_small_banks_keep_all_rows_with_native_fewer_live_codewords(count):
    keys = np.zeros((count, 128))
    memory = Memory(keys, unique_records(count), Config())
    report = memory.report["index"]
    assert report["nlist"] == math.ceil(math.sqrt(count))
    assert report["codewords_per_subquantizer"] == count
    assert report["effective_nprobe"] == min(8, math.ceil(math.sqrt(count)))
    assert report["code_dtype"] == "uint8"
    assert report["iterations"] == 8 and report["assignment_chunk_size"] == 256
    assert memory.index.codebooks.shape == (16, count, 8)
    ids, _ = memory.index_neighbors(direction(1))
    np.testing.assert_array_equal(ids, np.arange(count))
    assert sum(report["list_sizes"]) == count
    assert len(memory.records) == count
    assert len(memory.nodes) == count  # field4 prevents collapsing distinct words


def test_real_residual_pq_shortlist_and_exact_rerank():
    rng = np.random.default_rng(312)
    memory = Memory(rng.normal(size=(272, 128)), unique_records(272), Config())
    index = memory.index
    assert index.codebooks.shape == (16, 256, 8)
    assert index.codes.shape == (272, 16) and index.codes.dtype == np.uint8
    reconstruction = index.coarse_centroids[index.assignments].copy()
    for part in range(16):
        reconstruction[:, part * 8:(part + 1) * 8] += index.codebooks[part, index.codes[:, part]]
    # N>256 exercises actual quantization, not a full-vector exact-search shim.
    assert np.linalg.norm(reconstruction - memory.keys) > 1e-8
    query = direction(*rng.normal(size=128))
    coarse_distances = np.sum((index.coarse_centroids - query) ** 2, axis=1)
    lists = np.lexsort((np.arange(len(coarse_distances)), coarse_distances))[:8]
    candidates = np.concatenate([index.list_ids[index.list_offsets[c]:index.list_offsets[c + 1]] for c in lists])
    adc = np.sum((reconstruction[candidates] - query) ** 2, axis=1)
    shortlist = candidates[np.lexsort((candidates, adc))[:64]]
    similarities = np.clip(memory.keys[shortlist] @ query, -1, 1)
    rerank = np.lexsort((shortlist, -similarities))[:32]
    actual_ids, actual_similarities = memory.index_neighbors(query)
    np.testing.assert_array_equal(actual_ids, shortlist[rerank])
    np.testing.assert_allclose(actual_similarities, similarities[rerank], atol=1e-14)
    stats = memory.report["index"]["last_search"]
    assert stats["scanned_codes"] == len(candidates)
    assert stats["shortlist_size"] == min(64, len(candidates))
    assert stats["probed_lists"] == 8
    assert stats["scanned_codes"] < len(memory.records)
    assert memory.report["index"]["implementation"] == "numpy_lloyd_residual_ivfpq"
    assert "C=scanned codes<=N" in memory.report["complexity"]["ivfpq_symbols"]


def test_index_fitting_is_deterministic_and_chunked():
    rng = np.random.default_rng(71)
    keys = rng.normal(size=(33, 128))
    config = Config(index_chunk_size=7)
    left, right = Memory(keys, unique_records(33), config), Memory(keys, unique_records(33), config)
    for name in IVFPQ.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(left.index, name), getattr(right.index, name))
    assert left.fingerprint() == right.fingerprint()
    assert left.report["index"]["assignment_chunk_size"] == 7


def test_held_out_gate_is_measured_and_switches_only_after_passing(small_memory, monkeypatch):
    memory = small_memory
    before = memory.fingerprint()
    assert memory.effective_backend == "exact"
    assert memory.report["validation"]["recall_at_32"] is None
    assert memory.report["fallback_reason"] == "held_out_validation_required"
    query = direction(1, .3)
    memory.retrieve(query)
    assert memory.report["telemetry"].get("index_queries", 0) == 0
    queries = np.stack((query, direction(-1, .3), memory.keys[0]))
    expected = [len(set(memory.exact_neighbors(q)[0]) & set(memory.index_neighbors(q)[0])) for q in queries]
    gate = memory.validate_index(queries)
    assert gate["hits"] == expected
    assert gate["recall_at_32"] == sum(expected) / (3 * 32)
    assert gate["passed"] and gate["effective_backend"] == "ivfpq"
    assert gate["shared_train_queries"] == 1 and gate["independent_queries"] == 2
    assert memory.fingerprint() == before  # gate/telemetry do not mutate the banks

    def forbidden_exact(*args, **kwargs):
        raise AssertionError("Passing ANN gate must use the native index")

    monkeypatch.setattr(memory, "exact_neighbors", forbidden_exact)
    result = memory.retrieve(query)
    assert len(result.indices) == 32
    assert memory.fingerprint() == before
    gate["hits"][0] = -1
    assert memory.report["validation"]["hits"][0] == expected[0]


def test_actual_failed_recall_stays_exact_and_reports_reason():
    # Orthogonal training points leave singleton IVF cells: nprobe=1 cannot
    # retrieve 32 neighbors there, even though small-bank PQ is lossless.
    memory = Memory(np.eye(128)[:100], unique_records(100), Config(nprobe=1))
    sizes = np.diff(memory.index.list_offsets)
    nonempty = np.flatnonzero(sizes)
    cell = int(nonempty[np.argmin(sizes[nonempty])])
    row = int(memory.index.list_ids[memory.index.list_offsets[cell]])
    query = memory.keys[row].copy()
    query[-1] = .001
    exact, _ = memory.exact_neighbors(query)
    approximate, _ = memory.index_neighbors(query)
    measured = len(set(exact) & set(approximate)) / 32
    gate = memory.validate_index([query])
    assert gate["recall_at_32"] == measured < .98
    assert not gate["passed"] and memory.effective_backend == "exact"
    assert memory.report["fallback_reason"] == "recall_at_32_below_threshold"
    result = memory.retrieve(query)
    np.testing.assert_array_equal(result.indices, exact)
    assert len(result.indices) == 32
    assert memory.report["telemetry"]["index_topk_underfilled"] > 0
    restored = Memory.from_state_dict(memory.state_dict(), memory.config)
    assert restored.report["validation"] == memory.report["validation"]
    assert restored.effective_backend == "exact"


def test_new_underfilled_probe_after_gate_pass_has_explicit_exact_fallback():
    memory = Memory(np.eye(128)[:100], unique_records(100), Config(nprobe=1, shortlist=100))
    index = memory.index
    sizes = np.diff(index.list_offsets)
    large = int(np.argmax(sizes))
    large_ids = index.list_ids[index.list_offsets[large]:index.list_offsets[large + 1]]
    assert len(large_ids) > 32
    validation = memory.keys[large_ids].sum(axis=0)
    assert memory.validate_index([validation])["passed"]
    small = int(np.flatnonzero(sizes == 1)[0])
    row = int(index.list_ids[index.list_offsets[small]])
    query = memory.keys[row].copy()
    query[-1] = .001
    expected, _ = memory.exact_neighbors(query)
    actual = memory.retrieve(query)
    np.testing.assert_array_equal(actual.indices, expected)
    assert memory.report["telemetry"]["inference_underfilled_exact_fallback"] == 1
    assert memory.report["index"]["last_search"]["returned_neighbors"] == 1


def test_explicit_exact_branch_remains_exact_after_passing_gate(monkeypatch):
    memory = Memory(np.eye(128)[:8], unique_records(8), Config(index_backend="exact"))
    assert memory.validate_index([direction(1, 1)])["passed"]
    assert memory.effective_backend == "exact"
    assert memory.report["fallback_reason"] == "explicit_exact_backend"

    def forbidden_index(*args, **kwargs):
        raise AssertionError("A8 must not use IVFPQ inference")

    monkeypatch.setattr(memory, "index_neighbors", forbidden_index)
    np.testing.assert_array_equal(memory.retrieve(direction(1)).indices,
                                  memory.exact_neighbors(direction(1))[0])


@pytest.mark.parametrize("first_count,second_count", [(4, 5), (5, 4)])
def test_rare_groups_cannot_be_merge_source_or_target(first_count, second_count):
    a, b = direction(1), direction(1, .05)
    keys = [a] * first_count + [b] * second_count
    records = [record("same", document=0) for _ in keys]
    memory = Memory(keys, records, Config())
    assert len(memory.records) == 9
    assert len(memory.nodes) == 2
    assert sorted(node.count for node in memory.nodes) == [4, 5]
    assert memory.report["semantic"]["approximate_merges"] == 0
    assert memory.report["semantic"]["rare_nodes_retained"] == 1


def test_exact_bootstrap_allows_weighted_merge_only_at_document_end():
    a, b = direction(1), direction(1, .05)
    keys = [a] * 4 + [b] * 5 + [a]
    records = [record("same", document=0) for _ in range(9)] + [record("same", document=1)]
    memory = Memory(keys, records, Config())
    assert len(memory.records) == 10 and len(memory.nodes) == 1
    assert memory.nodes[0].count == 10
    expected = 5 * a + 5 * b
    np.testing.assert_allclose(memory.nodes[0].prototype, expected / np.linalg.norm(expected))
    events = memory.report["semantic"]["merge_events"]
    assert len(events) == 1
    assert events[0]["end_record"] == 9 and events[0]["document"] == 1
    assert events[0]["source_count"] == events[0]["target_count"] == 5
    np.testing.assert_array_equal(memory.S.record_nodes, np.zeros(10, dtype=int))
    assert memory.report["semantic"]["graph_transitions"] == 8  # no doc0 -> doc1 edge
    restored = Memory.from_state_dict(memory.state_dict(), memory.config)
    assert restored.report["semantic"] == memory.report["semantic"]
    assert restored.fingerprint() == memory.fingerprint()


def test_field4_bootstrap_and_merge_tv_checks_w_r_b_but_not_concept():
    key = direction(1)
    rare = Memory([key] * 8, [record("same", concept=0)] * 4 + [record("same", concept=1)] * 4, Config())
    assert len(rare.nodes) == 2
    assert rare.report["semantic"]["exact_groups"] == 2
    mature = Memory([key] * 10, [record("same", concept=0)] * 5 + [record("same", concept=1)] * 5, Config())
    assert len(mature.nodes) == 1
    assert mature.nodes[0].field_counts[2] == {0: 5, 1: 5}
    for change in ({"word": "different"}, {"role": "PRED"}, {"boundary": "BOUNDARY"}):
        other = record(**{"word": "same", **change})
        protected = Memory([key] * 10, [record("same")] * 5 + [other] * 5, Config())
        assert len(protected.nodes) == 2
        assert protected.report["semantic"]["approximate_merges"] == 0


def test_graph_uses_original_adjacent_rows_never_crosses_eos_or_documents():
    records = [record("a", document=0, position=98),
               record("b", document=1, position=21),
               record("EOS", boundary="EOS", document=1, position=44),
               record("c", document=1, position=17),
               record("d", document=1, position=1000),
               record("e", document=0, position=0)]
    memory = Memory(np.eye(128)[:6], records, Config())
    a, b, eos, c, d, e = map(int, memory.S.record_nodes)
    assert memory.graph[a] == {} and memory.graph[eos] == {}
    assert memory.graph[b] == {eos: 1}
    assert memory.graph[c] == {d: 1}
    assert memory.graph[d] == {} and memory.graph[e] == {}
    with pytest.raises(TypeError):
        memory.graph[b][c] = 1


def test_nearest_node_matches_lexsort_for_full_subsets_and_zero_query(small_memory):
    memory = small_memory
    rng = np.random.default_rng(452)
    count = len(memory.nodes)
    subsets = (None, np.arange(count), np.arange(1, count, 3), rng.permutation(count),
               rng.choice(count, size=9, replace=False).tolist(),
               np.array([19, 3, 19, 2], dtype=np.int32), (7,))
    queries = [direction(0), direction(1), *memory.keys[:3]]
    queries.extend(direction(*rng.normal(size=128)) for _ in range(5))
    before = memory.fingerprint()
    for query in queries:
        for ids in subsets:
            expected = nearest_node_lexsort_reference(memory, query, ids)
            actual = memory._nearest_node(query, ids)
            assert actual == expected
            assert type(actual[0]) is int and type(actual[1]) is float
            assert actual[1].hex() == expected[1].hex()
    assert memory.fingerprint() == before


@pytest.mark.parametrize("equal_first_records", [False, True])
def test_nearest_node_ties_preserve_first_record_and_subset_order(equal_first_records):
    memory = Memory([direction(-1), direction(1), direction(1), direction(1)],
                    unique_records(4), Config())
    if equal_first_records:
        # Synthetic duplicate ranks exercise lexsort's stable final tie-break.
        first = memory.S.first_records.copy()
        first[1:] = first[1]
        first.setflags(write=False)
        memory.S = replace(memory.S, first_records=first)
    cases = ((None, 1), ([3, 2, 1, 0], 3 if equal_first_records else 1),
             ([3, 2, 3], 3 if equal_first_records else 2))
    for ids, winner in cases:
        actual = memory._nearest_node(direction(1), ids)
        assert actual == nearest_node_lexsort_reference(memory, direction(1), ids)
        assert actual == (winner, 1.0)


@pytest.mark.parametrize("scores,winner", [
    ([.5, np.nextafter(.5, 1.0), 0.0, -.5], 1),
    ([-.5, np.nextafter(-.5, 0.0), -.75, -1.0], 1),
    ([np.nextafter(1.0, 2.0), 1.25, 1.0, 0.0], 0),
    ([-1.25, np.nextafter(-1.0, -2.0), -1.5, -1.0], 0),
    ([np.nextafter(1.0, 0.0), 1.0, np.nextafter(1.0, 2.0), -1.0], 1),
], ids=["positive-ulp", "negative-ulp", "upper-clip", "lower-clip", "clip-boundary"])
def test_nearest_node_near_ties_and_clipping_match_lexsort(scores, winner):
    memory = Memory(np.eye(128)[:4], unique_records(4), Config())
    # Probe the internal scorer directly: normalization would erase overshoots.
    query = np.zeros(128)
    query[:4] = scores
    for ids in (None, [3, 2, 1, 0], [1, 0]):
        actual = memory._nearest_node(query, ids)
        expected = nearest_node_lexsort_reference(memory, query, ids)
        assert actual == expected == (winner, float(np.clip(scores[winner], -1.0, 1.0)))
        assert actual[1].hex() == expected[1].hex()


def test_nearest_node_singleton_matches_lexsort():
    memory = Memory([direction(1)], [record()], Config())
    for query in (direction(1), direction(-1), direction(0), direction(1, 1)):
        for ids in (None, [0], np.array([0], dtype=np.int32), [0, 0]):
            actual = memory._nearest_node(query, ids)
            expected = nearest_node_lexsort_reference(memory, query, ids)
            assert actual == expected
            assert actual[1].hex() == expected[1].hex()


def test_nearest_node_avoids_full_prototype_copy_and_lexsort(small_memory, monkeypatch):
    memory = small_memory
    bank = memory.S
    query, ids = direction(1, .25), [9, 4, 9, 2]
    full = nearest_node_lexsort_reference(memory, query)
    subset = nearest_node_lexsort_reference(memory, query, ids)

    class UnindexedPrototypes(np.ndarray):
        def __getitem__(self, index):
            raise AssertionError("Full-bank scoring must not index the prototype matrix")

        def __matmul__(self, other):
            return np.asarray(self) @ other

    def forbidden_sort(*args, **kwargs):
        raise AssertionError("Nearest-node selection must not sort candidates")

    monkeypatch.setattr(np, "lexsort", forbidden_sort)
    monkeypatch.setattr(memory, "S", replace(bank, prototypes=bank.prototypes.view(UnindexedPrototypes)))
    assert memory._nearest_node(query) == full
    monkeypatch.setattr(memory, "S", bank)
    assert memory._nearest_node(query, ids) == subset


def test_nearest_node_empty_subset_keeps_index_error(small_memory):
    for ids in ([], (), np.array([], dtype=np.int64)):
        with pytest.raises(IndexError) as historical:
            nearest_node_lexsort_reference(small_memory, direction(1), ids)
        with pytest.raises(IndexError) as actual:
            small_memory._nearest_node(direction(1), ids)
        assert str(actual.value) == str(historical.value)


def test_nearest_node_preserves_retrieval_results(chain_memory, monkeypatch):
    memory = chain_memory
    query = direction(1)
    previous_nodes = (None, 0, 1, 2)
    before = memory.fingerprint()
    actual = [memory.retrieve(query, previous_node=node) for node in previous_nodes]
    monkeypatch.setattr(memory, "_nearest_node",
                        lambda query, ids=None: nearest_node_lexsort_reference(memory, query, ids))
    expected = [memory.retrieve(query, previous_node=node) for node in previous_nodes]
    for result, reference in zip(actual, expected):
        np.testing.assert_array_equal(result.indices, reference.indices)
        np.testing.assert_array_equal(result.similarities, reference.similarities)
        for name in ("probabilities", "prediction", "tokens", "route", "node", "entropy",
                     "agreement", "p_e", "p_s"):
            assert getattr(result, name) == getattr(reference, name)
    assert memory.fingerprint() == before


def test_successor_laplace_fields_pointer_effect_and_disable_control(chain_memory):
    memory = chain_memory
    a, b, eos = map(int, memory.S.record_nodes[:3])
    initial = memory.retrieve(direction(1))
    assert initial.node == a and initial.route == "global" and initial.p_s is None
    assert initial.entropy is None and initial.agreement is None
    pointer = memory.retrieve(direction(1), previous_node=a)
    disabled = memory.retrieve(direction(1), previous_node=a, use_semantic=False)
    assert pointer.route == "pointer" and pointer.node == b
    assert pointer.entropy == pytest.approx(0) and pointer.agreement == pytest.approx(.95)
    assert pointer.prediction[0] == "follow" and disabled.prediction[0] == "cue"
    assert disabled.route == "global" and disabled.p_s is None and disabled.node is None
    assert pointer.p_e == disabled.p_e
    assert_distributions(pointer.probabilities)
    assert_distributions(pointer.p_e)
    assert_distributions(pointer.p_s)
    for f in range(4):
        assert set(pointer.p_s[f]) == set(memory.vocabulary[f])
        node = memory.nodes[b]
        denominator = node.count + len(memory.vocabulary[f])
        for value in memory.vocabulary[f]:
            assert pointer.p_s[f][value] == pytest.approx((node.field_counts[f].get(value, 0) + 1) / denominator)
            assert pointer.probabilities[f][value] == pytest.approx(
                .5 * pointer.p_e[f].get(value, 0) + .5 * pointer.p_s[f][value])
    for token in pointer.tokens.values():
        assert token.head == 0 and token.deprel == "dep" and token.role == "MOD"
    # The returned node is the CURRENT matched node, not its next successor.
    last = memory.retrieve(direction(-1), previous_node=pointer.node)
    assert last.node == eos and last.p_s[0]["EOS"] > last.p_s[0]["follow"]
    no_edge = memory.retrieve(direction(1), previous_node=eos)
    assert no_edge.route == "global" and no_edge.node == a and no_edge.p_s is None
    assert memory.report["telemetry"]["episode_steps"] == memory.report["telemetry"]["retrievals"] == 5
    assert not memory.report["semantic"]["search_speedup_claimed"]


def test_successor_fields_are_weighted_by_original_edge_counts():
    keys, records = [], []
    for doc, word in enumerate(("b", "b", "c")):
        keys.extend((direction(1), direction(0, 1) if word == "b" else direction(0, 0, 1)))
        records.extend((record("a", document=doc), record(word, concept=0 if word == "b" else 1, document=doc)))
    memory = Memory(keys, records, Config())
    previous = int(memory.S.record_nodes[0])
    result = memory.retrieve(direction(0, 1), previous_node=previous)
    expected = tuple(dict.fromkeys(v, 0.0) for v in memory.vocabulary)
    outgoing = memory.graph[previous]
    assert sorted(outgoing.values()) == [1, 2]
    for successor, count in outgoing.items():
        for aggregate, field in zip(expected, memory.node_probabilities(successor)):
            for value, probability in field.items():
                aggregate[value] += count / 3 * probability
    for actual, wanted in zip(result.p_s, expected):
        assert actual == pytest.approx(wanted)
    assert result.entropy == pytest.approx(-sum((c / 3) * math.log(c / 3) for c in outgoing.values()))


def test_high_entropy_or_bad_agreement_forces_global():
    keys, records = [], []
    for doc in range(4):
        keys.extend((direction(1), np.eye(128)[doc + 1]))
        records.extend((record("a", document=doc), record(f"b{doc}", document=doc)))
    memory = Memory(keys, records, Config())
    initial = memory.retrieve(direction(1))
    uncertain = memory.retrieve(direction(0, 1), previous_node=initial.node)
    assert uncertain.entropy == pytest.approx(math.log(4))
    assert uncertain.agreement == pytest.approx(1)
    assert uncertain.route == "global" and uncertain.probabilities == uncertain.p_e
    confident = Memory([direction(1), direction(-1)], [record("a"), record("b")], Config())
    disagreement = confident.retrieve(direction(1), previous_node=0)
    assert disagreement.entropy == pytest.approx(0) and disagreement.agreement == pytest.approx(-1)
    assert disagreement.route == "global" and disagreement.probabilities == disagreement.p_e


@pytest.mark.parametrize("config", [Config(theta_h=0), Config(theta_agree=1)])
def test_pointer_thresholds_are_strict(config):
    memory = Memory([direction(1)] * 2, [record("a"), record("b")], config)
    result = memory.retrieve(direction(1), previous_node=0)
    assert result.entropy == pytest.approx(0) and result.agreement == pytest.approx(1)
    assert result.route == "global"


def test_semantic_config_toggle_and_every_static_array_is_readonly(chain_memory):
    memory = chain_memory
    disabled_config = replace(memory.config, semantic_enabled=False)
    disabled = Memory(memory.keys, memory.records, disabled_config)
    assert disabled.retrieve(direction(1), previous_node=0).route == "global"
    assert disabled.retrieve(direction(1), previous_node=0, use_semantic=True).route == "pointer"
    before = memory.fingerprint()
    for array in memory._arrays().values():
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array.flat[0] = 0
    for node in memory.nodes:
        assert not node.prototype.flags.writeable
        with pytest.raises(TypeError):
            node.field_counts[0]["injected"] = 1
    result = memory.retrieve(direction(1), previous_node=0)
    result.probabilities[0]["injected"] = 2.0
    result.tokens.clear()
    report = memory.report
    report["validation"]["passed"] = True
    assert memory.fingerprint() == before
    assert not memory.report["validation"]["passed"]


def test_numpy_json_roundtrip_preserves_index_graph_gate_and_token_metadata(chain_memory, monkeypatch):
    memory = chain_memory
    memory.validate_index([direction(1, .02)])
    before = memory.retrieve(direction(1), previous_node=0)
    payload = memory.state_dict()
    metadata = json.loads(json.dumps(payload["metadata"], allow_nan=False))
    stream = io.BytesIO()
    np.savez(stream, **payload["arrays"])
    stream.seek(0)
    with np.load(stream, allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}

    def forbidden_fit(*args, **kwargs):
        raise AssertionError("Restoring must not refit either bank or the index")

    monkeypatch.setattr(IVFPQ, "fit", forbidden_fit)
    monkeypatch.setattr("ziwago.v2_spec.memory._semantic", forbidden_fit)
    restored = Memory.from_state_dict({"arrays": arrays, "metadata": metadata}, memory.config)
    assert restored.fingerprint() == memory.fingerprint()
    assert restored.records == memory.records and restored.graph == memory.graph
    assert restored.report["validation"] == memory.report["validation"]
    assert restored.effective_backend == "ivfpq"
    assert restored.report["telemetry"] == {}
    for name, expected in memory._arrays().items():
        np.testing.assert_array_equal(restored._arrays()[name], expected)
        assert not restored._arrays()[name].flags.writeable
    after = restored.retrieve(direction(1), previous_node=0)
    np.testing.assert_array_equal(after.indices, before.indices)
    np.testing.assert_array_equal(after.similarities, before.similarities)
    assert (after.probabilities, after.p_e, after.p_s, after.prediction, after.node,
            after.entropy, after.agreement, after.tokens) == (
                before.probabilities, before.p_e, before.p_s, before.prediction, before.node,
                before.entropy, before.agreement, before.tokens)
    arrays["keys"][:] = 0
    metadata["records"][0]["token"]["head"] = 900
    assert restored.fingerprint() == memory.fingerprint()
    assert restored.records[0].token.head == 7


@pytest.mark.parametrize("bad", [np.empty((0, 128)), np.zeros((2, 127)), np.zeros(128),
                                np.full((1, 128), np.nan), np.full((1, 128), np.inf)])
def test_invalid_validation_rejected_and_cannot_leave_gate_enabled(small_memory, bad):
    assert small_memory.validate_index([direction(1, 1)])["passed"]
    with pytest.raises(ValueError):
        small_memory.validate_index(bad)
    assert small_memory.report["validation"]["status"] == "rejected"
    assert small_memory.effective_backend == "exact"


@pytest.mark.parametrize("variant", ["same", "copy", "permuted", "scaled", "subset"])
def test_train_keys_are_not_held_out_validation(small_memory, variant):
    keys = small_memory.keys
    candidates = {"same": keys, "copy": keys.copy(), "permuted": keys[::-1].copy(),
                  "scaled": keys * 3, "subset": keys[:1].copy()}
    with pytest.raises(ValueError, match="independent"):
        small_memory.validate_index(candidates[variant])
    assert small_memory.effective_backend == "exact"
    assert small_memory.report["validation"]["recall_at_32"] is None


@pytest.mark.parametrize("keys,records", [([], []), (np.zeros((1, 127)), [record()]),
                                         (np.zeros((2, 128)), [record()]),
                                         (np.full((1, 128), np.nan), [record()]),
                                         (np.full((1, 128), np.inf), [record()]),
                                         (np.zeros((1, 128), dtype=complex), [record()])])
def test_malformed_training_keys_rejected(keys, records):
    with pytest.raises(ValueError):
        Memory(keys, records, Config())


@pytest.mark.parametrize("key", [np.zeros(127), np.zeros((1, 128)), np.full(128, np.nan),
                                np.full(128, np.inf), np.zeros(128, dtype=complex)])
def test_malformed_query_keys_rejected(small_memory, key):
    for method in (small_memory.retrieve, small_memory.exact_neighbors, small_memory.index_neighbors):
        with pytest.raises(ValueError):
            method(key)


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_invalid_neighbor_budgets_rejected(small_memory, k):
    for method in (small_memory.exact_neighbors, small_memory.index_neighbors):
        with pytest.raises(ValueError, match="positive integer"):
            method(direction(1), k=k)


@pytest.mark.parametrize("node", [-1, 10000, True, 1.5])
def test_invalid_previous_node_rejected(small_memory, node):
    with pytest.raises(ValueError, match="node"):
        small_memory.retrieve(direction(1), previous_node=node)


def test_checkpoint_corruption_and_inconsistent_validation_rejected(small_memory):
    payload = small_memory.state_dict()
    with pytest.raises(ValueError, match="config"):
        Memory.from_state_dict(payload, replace(small_memory.config, seed=900))
    payload["arrays"]["index_codes"] = payload["arrays"]["index_codes"].astype(np.int64)
    with pytest.raises(ValueError, match="array"):
        Memory.from_state_dict(payload, small_memory.config)
    small_memory.validate_index([direction(1, 1)])
    payload = small_memory.state_dict()
    payload["metadata"]["validation"]["recall_at_32"] = .5
    with pytest.raises(ValueError, match="gate"):
        Memory.from_state_dict(payload, small_memory.config)
    payload = small_memory.state_dict()
    payload["metadata"]["records"][0]["token"]["lemma"] = "corrupted"
    with pytest.raises(ValueError, match="fingerprint"):
        Memory.from_state_dict(payload, small_memory.config)
    payload = small_memory.state_dict()
    payload["metadata"]["graph"][0] = [[1, 1]]
    with pytest.raises(ValueError, match="adjacency"):
        Memory.from_state_dict(payload, small_memory.config)
