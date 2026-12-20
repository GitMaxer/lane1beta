"""Focused v2 contracts. Do not run concurrently with the v1 resource grid."""
from collections import Counter
from dataclasses import FrozenInstanceError, replace
import json
import math

import numpy as np
import pytest

from ziwago.v2_spec.config import ACTIONS, CONTENT_ROLES, INPUTS, NONE, OTHER, ROLES, Config
from ziwago.v2_spec.learning import (Automaton, _st_local_ce, action_class_weights,
                                    gold_action_features, gold_actions)
from ziwago.v2_spec.state import (EOS_TOKEN, FixedVectors, State, Token, Valency, Vocabulary,
                                 input_class, norm, onehot)


DOG = Token("dog", "dog", "NOUN", "nsubj", 2, "SUBJ")
SING = Token("sings", "sing", "VERB", "root", 0, "PRED")
BITE = Token("bites", "bite", "VERB", "acl:relcl", 1, "PRED")
CAT = Token("cat", "cat", "NOUN", "obj", 2, "OBJ")
MARKER = Token("that", "that", "SCONJ", "mark", 3, "REL", "IN")
COMMA = Token(",", ",", "PUNCT", role="BOUNDARY")
PERIOD = Token(".", ".", "PUNCT", role="BOUNDARY")


def components(**changes):
    config = Config(automaton="manual", index_backend="exact", **changes)
    vocabulary = Vocabulary([[DOG, SING, BITE, CAT, MARKER, COMMA, PERIOD]])
    vectors = FixedVectors(vocabulary, config)
    automaton = Automaton(vectors, config)
    return config, vocabulary, vectors, automaton, State(vectors, automaton)


def trained_components(**changes):
    config = Config(automaton="trained", index_backend="exact", **changes)
    documents = [[DOG, SING, PERIOD], [CAT, SING]]
    vocabulary = Vocabulary(documents)
    vectors = FixedVectors(vocabulary, config)
    return config, documents, vectors, Automaton(vectors, config)


def test_token_and_tiny_vocabulary_are_context_free():
    with pytest.raises(FrozenInstanceError):
        DOG.head = 99
    conflicting = replace(DOG, head=8, role="IOBJ", deprel="iobj")
    vocabulary = Vocabulary([[DOG, conflicting]])
    assert len(vocabulary.concepts) == 258
    assert vocabulary.concepts[0] == ("dog", "NOUN")
    assert all(slot is None for slot in vocabulary.concepts[1:256])
    assert len(vocabulary.concept_ids) == 1
    assert vocabulary.concept(DOG) == 0
    assert vocabulary.concept(SING) == OTHER
    assert vocabulary.concept(PERIOD) == NONE
    assert vocabulary.concept_type(3) == "OTHER"
    assert vocabulary.tokens["dog"] == Token("dog", "dog", "NOUN")
    assert all(t.role == "MOD" and t.head == 0 and t.deprel == "dep" for t in vocabulary.tokens.values())
    assert vocabulary.word_id(DOG) == vocabulary.words.index("dog")
    assert vocabulary.word_id(Token("novel", "novel", "NOUN")) == vocabulary.words.index("UNK")
    with pytest.raises(ValueError):
        vocabulary.concept_type(-1)


def test_real_concepts_fill_only_256_train_ranked_slots():
    tokens = [Token(f"word{i}", f"lemma{i:03d}", "NOUN") for i in range(260)]
    vocabulary = Vocabulary([tokens + [tokens[-1]]])
    assert vocabulary.concept(tokens[-1]) == 0
    assert len(vocabulary.concept_ids) == 256
    assert sum(vocabulary.concept(token) == OTHER for token in tokens) == 4
    assert Vocabulary([]).concept(DOG) == OTHER


@pytest.mark.parametrize("token,expected", [
    (PERIOD, "PUNCT"), (COMMA, "OTHER"), (DOG, "NP"), (SING, "VERB"),
    (Token("not", "not", "ADV"), "NEG"), (Token("soft", "soft", "ADJ"), "MOD"),
    (Token("in", "in", "ADP"), "PREP"), (Token("has", "have", "AUX"), "AUX"),
    (MARKER, "COMP"), (Token("who", "who", "PRON"), "COMP"),
    (Token("whose", "whose", "DET", xpos="WDT"), "COMP"),
    (Token("that", "that", "ADP", xpos="IN"), "COMP"),
    (Token("which", "which", "X", xpos="WDT"), "COMP"),
    (Token("that", "that", "NOUN"), "NP"),
    (Token("really", "really", "ADV"), "OTHER"),
])
def test_input_priority_without_gold_annotation(token, expected):
    assert input_class(token) == expected
    assert input_class(replace(token, role="EOS", head=999, deprel="secret")) == expected


def test_dimensions_fixed_arrays_and_lambda_initialization():
    config, vocabulary, vectors, automaton, state = components()
    expected = {"W_E": (128, 192), "W_x": (256, 128), "P_l": (64, 384),
                "P_h": (64, 256), "P": (128, 146), "E_r": (10, 64),
                "E_in": (9, 64), "E_c": (258, 64), "rho_r": (7, 256)}
    for name, shape in expected.items():
        array = getattr(vectors, name)
        assert array.shape == shape
        assert not array.flags.writeable
    for name in ("W_E", "W_x", "P_l", "P_h", "P"):
        np.testing.assert_allclose(np.linalg.norm(getattr(vectors, name), axis=0), 1)
    np.testing.assert_allclose(vectors.rho_r @ vectors.rho_r.T, np.eye(7), atol=1e-12)
    np.testing.assert_allclose(vectors.lambdas, config.lambda_init)
    assert vectors.alpha.flags.writeable
    assert vectors.word(DOG).shape == vectors.concept(vocabulary.concept(DOG)).shape == (64,)
    assert vectors.input(DOG).shape == (256,)
    assert vectors.event(DOG, "SUBJ", vocabulary.concept(DOG)).shape == (128,)
    assert state.key().shape == (128,)
    assert state.phi(DOG).shape == (340,)
    assert state.S.shape == (4, 64) and state.l.shape == (3, 128) and state.a.shape == (258,)
    assert automaton.W_1.shape == (256, 340)
    assert automaton.W_state.shape == (10, 256) and automaton.W_act.shape == (4, 256)
    assert isinstance(state.counters, Counter)
    np.testing.assert_array_equal(norm(np.zeros(3)), np.zeros(3))
    np.testing.assert_allclose(np.linalg.norm(state.key()), 1)
    for value in vars(vectors).values():
        assert not type(value).__module__.startswith("torch")


def test_causal_query_and_transition_never_use_gold_or_predicted_role_as_input():
    _, _, vectors, automaton, left = components()
    right = State(vectors, automaton)
    initial = left.key().copy()
    for _ in range(3):
        np.testing.assert_array_equal(left.key(), initial)
    left_result = left.advance(DOG, predicted_role="OBJ")
    right_result = right.advance(replace(DOG, role="EOS", head=999, deprel="secret"), predicted_role="OBJ")
    # START x NP -> SUBJ; using predicted OBJ as transition input would give OBJ.
    assert left_result["next_role"] == "SUBJ"
    assert left_result["event_role"] == "OBJ"
    assert left_result == right_result
    np.testing.assert_array_equal(left.key(), right.key())
    assert left.filled == {"OBJ"}
    assert not np.array_equal(initial, left.key())
    np.testing.assert_array_equal(left.phi(SING), left.phi(replace(SING, role="IOBJ", head=999)))
    assert left.predicate is None
    assert left.snapshot() == right.snapshot()
    json.dumps(left.snapshot(), allow_nan=False)


def test_live_action_phi_uses_only_pre_token_surface_context(monkeypatch):
    _, _, vectors, automaton, state = components()
    state.surface_words = ["dog", "that", "barked"]
    expected = state.phi(SING)[276:340].copy()
    observed = {}
    original_predict = automaton.predict

    def capture_predict(current_state, token):
        observed["phi"] = current_state.phi(token).copy()
        return original_predict(current_state, token)

    monkeypatch.setattr(automaton, "predict", capture_predict)
    state.advance(SING)
    np.testing.assert_array_equal(observed["phi"][276:340], expected)
    assert state.surface_words == ["that", "barked", "sings"]


def test_roll_is_left_and_recurrence_uses_live_per_channel_lambdas():
    _, _, vectors, _, state = components()
    before = norm(np.arange(256, dtype=float))
    state.h = before.copy()
    vectors.alpha[:] = np.linspace(-2, 2, 256)
    decay = vectors.lambdas.copy()
    expected = norm(decay * np.roll(before, -1) + (1 - decay) * vectors.input(DOG))
    state.advance(DOG)
    np.testing.assert_allclose(state.h, expected, atol=1e-14)
    assert np.ptp(decay) > 0
    assert np.all(decay > vectors.config.lambda_min) and np.all(decay < vectors.config.lambda_max)


def test_hrr_is_consumed_by_key_and_single_role_unbind_recovers_direction():
    config, vocabulary, vectors, automaton, state = components()
    state.advance(DOG, predicted_role="SUBJ")
    x = vectors.input(DOG)
    np.testing.assert_allclose(state.unbind("SUBJ"), x, atol=1e-10)
    with_hrr = state.key().copy()
    saved = state.B.copy()
    state.B[:] = 0
    assert not np.allclose(with_hrr, state.key())
    state.B[:] = saved
    off_config = replace(config, hrr_enabled=False)
    off_vectors = FixedVectors(vocabulary, off_config)
    off = State(off_vectors, Automaton(off_vectors, off_config))
    off.advance(DOG, predicted_role="SUBJ")
    np.testing.assert_allclose(off.h, state.h)
    np.testing.assert_allclose(off.l, state.l)
    assert not np.any(off.B)
    assert not np.allclose(with_hrr, off.key())


def test_role_evidence_uses_actual_debit_not_previous_role_or_global_exhaustion():
    config, vocabulary, _, _, state = components()
    first = state.advance(DOG, predicted_role="OBJ")
    assert first["depleted"] and first["significant"]
    assert state.filled == {"OBJ"}
    old_evidence = state.role_depletion["OBJ"]
    second = state.advance(DOG, predicted_role="SUBJ")
    assert state.role_depletion["OBJ"] == old_evidence
    np.testing.assert_allclose(state.n_r["SUBJ"], math.exp(-config.eta_dep))
    np.testing.assert_allclose(state.role_depletion["SUBJ"], second["depletion_amount"])
    np.testing.assert_allclose(state.a[vocabulary.concept(DOG)], math.exp(-2 * config.eta_dep))
    # A different role's new debit cannot be credited with all prior depletion.
    assert state.n_r["SUBJ"] < 1
    state.r = "NEG"  # inherited NEG x NOUN gate is closed
    before = state.l.copy(), state.B.copy(), dict(state.role_depletion)
    blocked = state.advance(CAT, predicted_role="SUBJ")
    assert not blocked["depleted"] and not blocked["significant"]
    np.testing.assert_array_equal(state.l, before[0])
    np.testing.assert_array_equal(state.B, before[1])
    assert dict(state.role_depletion) == before[2]


@pytest.mark.parametrize("kind", ["unknown", "none", "stop", "punctuation", "terminal_role"])
def test_special_or_gated_events_cannot_fill_roles(kind):
    _, vocabulary, vectors, _, state = components()
    token, concept, role = DOG, None, "SUBJ"
    if kind == "unknown":
        concept = OTHER
    elif kind == "none":
        concept = NONE
    elif kind == "stop":
        token = Token("really", "really", "ADV")
        concept = vocabulary.concept(DOG)
    elif kind == "punctuation":
        token, concept = COMMA, vocabulary.concept(DOG)
    else:
        role = "EOS"
    result = state.advance(token, predicted_role=role, predicted_concept=concept)
    assert not result["depleted"] and not result["significant"]
    assert not state.filled and not state.role_depletion
    assert not np.any(state.l) and not np.any(state.B)
    assert np.any(state.h)  # SSM's lexical input is not the significant-event buffer.
    np.testing.assert_array_equal(state.a, np.ones(258))


def test_hard_and_disabled_depletion_have_real_evidence_semantics():
    _, _, _, _, hard = components(depletion="hard")
    hard.advance(DOG)
    assert hard.a[hard.vocabulary.concept(DOG)] == 0
    evidence = dict(hard.role_depletion)
    result = hard.advance(DOG)
    assert not result["depleted"] and dict(hard.role_depletion) == evidence
    _, _, _, _, off = components(depletion="none")
    off.advance(DOG)
    off.advance(SING)
    assert not off.filled and not off.role_depletion
    np.testing.assert_array_equal(off.a, np.ones(258))
    assert off.valency.coverage(off) < off.config.theta_v


def test_push_pop_restores_parent_predicate_evidence_buffer_and_length():
    _, _, _, _, state = components()
    state.advance(DOG)
    state.advance(SING)
    parent = (state.r, state.predicate, dict(state.role_depletion), state.B.copy(), state.length)
    state.advance(MARKER)
    assert state.p == 1 and state.r == "REL"
    assert state.predicate is None and not state.filled and not np.any(state.B)
    state.advance(CAT, predicted_role="SUBJ")
    state.advance(SING, predicted_role="PRED")
    assert state.valency.coverage(state) >= state.config.theta_v
    before_h = state.h.copy()
    before_a = state.a.copy()
    result = state.advance(COMMA, forced_action="POP")
    assert result["action"] == "POP" and state.p == 0
    assert (state.r, state.predicate) == parent[:2]
    assert dict(state.role_depletion) == parent[2]
    np.testing.assert_array_equal(state.B, parent[3])
    assert state.length == parent[4] + 1
    assert not np.array_equal(state.h, before_h)
    np.testing.assert_array_equal(state.a, before_a)
    assert not state.boundary_pending
    np.testing.assert_array_equal(state.S, np.tile(state.vectors.E_r[0], (4, 1)))


def test_ready_child_can_pop_at_an_implicit_nonpunctuation_boundary():
    _, _, _, _, state = components()
    state.advance(DOG)
    state.advance(SING)
    state.advance(MARKER)
    state.advance(DOG, predicted_role="SUBJ")
    state.advance(SING, predicted_role="PRED")
    assert state.p == 1 and state.valency.coverage(state) >= state.config.theta_v
    continuation = Token("ran", "run", "VERB", role="PRED")
    result = state.advance(continuation, forced_action="POP")
    assert result["action"] == "POP" and not result["closure_signal"]
    assert result["closure_ready"] and state.p == 0
    assert state.counters["implicit_pop"] == 1


def test_structural_pop_is_not_blocked_by_low_valency_coverage():
    _, _, _, _, state = components()
    state.advance(DOG)
    state.advance(SING)
    state.advance(MARKER)
    # A predicate exists, but its required SUBJ evidence is absent.
    state.advance(SING, predicted_role="PRED")
    assert state.p == 1 and state.valency.coverage(state) < state.config.theta_v
    result = state.advance(Token("continued", "continue", "VERB"), forced_action="POP")
    assert result["action"] == "POP" and result["closure_ready"]
    assert state.p == 0 and state.counters["implicit_pop"] == 1


def test_parent_frame_changes_the_retrieval_key():
    _, _, vectors, automaton, _ = components()
    left = State(vectors, automaton)
    right = State(vectors, automaton)
    for state in (left, right):
        state.r, state.p = "REL", 1
    zero = np.zeros(256)
    left._frames.append({"r": "SUBJ", "B": zero.copy()})
    right._frames.append({"r": "OBJ", "B": zero.copy()})
    assert not np.array_equal(left.key(), right.key())


def test_child_reuse_does_not_recompute_parent_coverage_from_global_balance():
    _, _, _, _, state = components()
    state.advance(DOG)
    state.advance(SING)
    coverage = state.valency.coverage(state)
    evidence = dict(state.role_depletion)
    state.advance(MARKER)
    state.advance(DOG)
    state.advance(SING)
    state.advance(COMMA, forced_action="POP")
    assert state.p == 0
    assert state.role_depletion == evidence
    assert state.valency.coverage(state) == coverage


def test_structural_limits_neg_comp_and_disabled_stack_are_counted():
    _, _, _, automaton, state = components()
    state.advance(DOG)
    for _ in range(3):
        assert state.advance(MARKER)["action"] == "PUSH"
    assert state.p == 3
    frames_before = state.snapshot()["stack_roles"]
    assert state.advance(MARKER)["action"] == "SWAP"
    assert state.p == 3 and state.snapshot()["stack_roles"] == frames_before
    assert state.counters["stack_overflow"] == 1
    assert state.counters["action_constraint_hit"] == 1
    assert state.advance(COMMA, forced_action="POP")["action"] == "STAY"  # no predicate/coverage
    state.reset(eos=True)
    assert state.advance(COMMA, forced_action="POP", closure=True)["action"] == "STAY"
    assert state.counters["stack_underflow"] == 1
    state.r = "NEG"
    assert automaton.manual_successor("NEG", MARKER) == ("REL", "PUSH")
    assert state.advance(MARKER)["action"] == "SWAP"
    assert state.p == 0 and state.counters["constrained_PUSH_to_SWAP"] == 2
    _, _, _, _, no_stack = components(stack_enabled=False)
    no_stack.advance(DOG)
    assert no_stack.advance(MARKER)["action"] == "SWAP"
    assert no_stack.p == 0 and no_stack.counters["stack_disabled_action"] == 1


def test_invalid_nested_boundary_never_clears_stack():
    _, _, _, _, state = components()
    state.advance(DOG)
    state.advance(MARKER)
    frame = state._frames[0]["B"].copy()
    result = state.advance(PERIOD, boundary=True)
    assert result["boundary_requested"] and not result["boundary"]
    assert state.p == 1 and not state.boundary_pending
    assert state.counters["invalid_boundary_reset"] == 1
    assert not state.reset()
    assert state.p == 1 and state.counters["invalid_boundary_reset"] == 2
    np.testing.assert_array_equal(state._frames[0]["B"], frame)


def test_boundary_survives_key_and_one_eos_decision_then_prepares_once():
    config, vocabulary, vectors, automaton, state = components()
    state.advance(DOG)
    state.advance(SING)
    coverage = state.valency.coverage(state)
    state.advance(PERIOD)
    assert state.r == "BOUNDARY" and state.boundary_pending
    closed = state.snapshot()
    key = state.key().copy()
    np.testing.assert_array_equal(state.key(), key)
    assert state.snapshot() == closed
    assert state.valency.coverage(state) == coverage
    balance = state.a.copy()
    position = state.absolute_pos
    assert state.prepare_next()
    assert not state.prepare_next()
    assert state.r == "START" and state.length == 0 and state.absolute_pos == position
    assert state.predicate is None and not state.filled
    np.testing.assert_allclose(state.a, np.minimum(1, balance + config.rho_rec))
    assert not np.any(state.h) and not np.any(state.B) and not np.any(state.l)
    before_reset_count = state.counters["boundary_reset"]
    state.advance(DOG)
    assert state.counters["boundary_reset"] == before_reset_count
    # Automatic preparation includes non-EOS punctuation; caller need not duplicate it.
    state.advance(PERIOD)
    state.advance(COMMA)
    assert state.counters["boundary_reset"] == before_reset_count + 1
    state.advance(SING)
    state.advance(PERIOD)
    result = state.advance(EOS_TOKEN)
    assert result["next_role"] == "EOS"
    assert state.r == "START" and state.p == 0 and state.absolute_pos == 0
    np.testing.assert_array_equal(state.a, np.ones(258))
    assert not state.boundary_pending and not state.filled
    np.testing.assert_array_equal(state.key(), State(vectors, automaton).key())


def test_valency_no_predicate_weighted_product_and_fallback():
    config, _, _, _, state = components()
    state.advance(DOG)
    assert state.valency.coverage(state) == 0.0 and not state.valency.valid(state)
    state.advance(SING)
    assert state.predicate == "sing"
    weights = state.valency.entry("sing")["required"]
    expected = math.prod(1 / (1 + math.exp(-weight * (1 - config.theta_role) / config.kappa_v))
                         for weight in weights.values())
    np.testing.assert_allclose(state.valency.coverage(state), expected)
    assert state.valency.valid(state)
    assert state.valency.entry("sing")["required"]["PRED"] == 0.8
    state.advance(Token("can", "can", "AUX"))
    assert state.predicate == "sing"
    state.predicate = "unknown_predicate"
    assert state.valency.entry(state.predicate)["required"] == {"SUBJ": 1.0, "PRED": 1.0}
    assert not state.valency.valid(state)
    state.advance(PERIOD)
    assert state.valency.valid(state)
    state.p = 1
    assert not state.valency.valid(state)


def test_exact_ninety_row_manual_table_and_basic_constructions():
    _, _, _, automaton, state = components()
    rows = {
        "START": "BOUNDARY SUBJ PRED NEG MOD START PRED START START",
        "SUBJ": "BOUNDARY SUBJ PRED NEG MOD MOD PRED REL SUBJ",
        "PRED": "BOUNDARY OBJ PRED NEG MOD MOD PRED REL PRED",
        "OBJ": "BOUNDARY OBJ PRED NEG MOD MOD PRED REL OBJ",
        "IOBJ": "BOUNDARY IOBJ PRED NEG MOD MOD PRED REL IOBJ",
        "MOD": "BOUNDARY SUBJ PRED NEG MOD MOD PRED REL MOD",
        "NEG": "BOUNDARY SUBJ PRED NEG MOD MOD PRED REL NEG",
        "REL": "BOUNDARY SUBJ PRED NEG MOD MOD PRED REL REL",
        "BOUNDARY": "START START START START START START START START START",
        "EOS": "EOS EOS EOS EOS EOS EOS EOS EOS EOS",
    }
    assert len(automaton.table) == 90
    for role, names in rows.items():
        for cls, expected in zip(INPUTS, names.split()):
            successor, action = automaton.table[role, cls]
            assert successor == expected
            assert action == ("STAY" if role == "EOS" else "PUSH" if cls == "COMP" and expected == "REL" else "SWAP")
    assert [state.advance(token)["next_role"] for token in (DOG, SING, PERIOD)] == ["SUBJ", "PRED", "BOUNDARY"]
    state.reset(eos=True)
    assert [state.advance(token)["next_role"] for token in (DOG, BITE, CAT, PERIOD)] == ["SUBJ", "PRED", "OBJ", "BOUNDARY"]
    assert automaton.manual_successor("PRED", EOS_TOKEN) == ("EOS", "STAY")


def test_learned_iobj_is_not_replaced_by_manual_table():
    _, _, vectors, automaton = trained_components()
    automaton.W_state[ROLES.index("IOBJ")] = 10.0
    automaton.W_act[ACTIONS.index("SWAP")] = 10.0
    state = State(vectors, automaton)
    probabilities, actions = automaton.probabilities(state, DOG)
    assert probabilities.shape == (10,) and actions.shape == (4,)
    np.testing.assert_allclose([probabilities.sum(), actions.sum()], [1, 1])
    assert automaton.manual_successor("START", DOG)[0] == "SUBJ"
    assert state.advance(DOG)["next_role"] == "IOBJ"
    assert state.filled == {"IOBJ"}


def relative_document():
    return [Token("man", "man", "NOUN", "nsubj", 6, "SUBJ"),
            Token("that", "that", "SCONJ", "mark", 4, "REL"),
            Token("dogs", "dog", "NOUN", "nsubj", 4, "SUBJ"),
            Token("bite", "bite", "VERB", "acl:relcl", 1, "PRED"),
            Token(",", ",", "PUNCT", "punct", 4, "BOUNDARY"),
            Token("sings", "sing", "VERB", "root", 0, "PRED"),
            Token(".", ".", "PUNCT", "punct", 6, "BOUNDARY")]


def test_gold_actions_close_after_subtree_without_stealing_last_filler():
    document = relative_document()
    actions = gold_actions(document)
    assert len(actions) == len(document) + 1
    assert actions == ["SWAP", "PUSH", "SWAP", "SWAP", "POP", "SWAP", "SWAP", "STAY"]
    assert actions.depths == [0, 0, 1, 1, 1, 0, 0, 0]
    assert actions.report["counts"]["PUSH"] == actions.report["counts"]["POP"] == 1
    assert not actions.report["issues"]
    json.dumps(actions.report, allow_nan=False)
    # The last verb belongs to the nested frame, even though its label is POP's target predecessor.
    assert actions[3] == "SWAP" and actions[4] == "POP"


def test_gold_action_context_is_causal_and_tracks_parent_clause_state():
    document = relative_document()
    actions = gold_actions(document)
    context = actions.contexts[4]
    assert context == {"role": "PRED", "depth": 1, "last_action": "SWAP",
                       "parent_role": "SUBJ", "predicate_seen": True,
                       "parent_predicate_seen": False}
    vocabulary = Vocabulary([document])
    vectors = FixedVectors(vocabulary, Config(index_backend="exact"))
    features = gold_action_features(document, actions, vectors)
    assert features.shape == (len(document) + 1, 340)
    np.testing.assert_array_equal(features[4, :64], vectors.E_r[ROLES.index("PRED")])
    np.testing.assert_array_equal(features[4, 192:196], onehot("SWAP", ACTIONS))
    np.testing.assert_array_equal(features[4, 196:200], np.eye(4)[1])
    np.testing.assert_array_equal(features[4, 264:274], onehot("SUBJ"))
    np.testing.assert_array_equal(features[4, 274:276], [1.0, 0.0])
    expected_surface = norm(0.25 * vectors.word("that") + 0.5 * vectors.word("dogs")
                            + vectors.word("bite"))
    np.testing.assert_allclose(features[4, 276:340], expected_surface)
    # A hard sentence boundary resets the next causal prefix to START.
    assert actions.contexts[-1]["role"] == "START"


def test_gold_action_impossible_closure_and_depth_are_reported():
    document = relative_document()[:4]
    document[0] = replace(document[0], head=0)
    actions = gold_actions(document)
    assert len(actions) == 5 and actions[-1] == "STAY"
    assert actions.report["counts"]["impossible_closure"] == 1
    # Four nested COMP subtrees require depth four; only three are representable.
    deep = []
    for level in range(4):
        deep.append(Token(f"noun{level}", f"noun{level}", "NOUN", "nsubj", 13 if level == 0 else 13 - level, "SUBJ"))
        deep.append(Token("that", "that", "SCONJ", "mark", 12 - level, "REL"))
    for level in reversed(range(4)):
        deep.append(Token(f"verb{level}", f"verb{level}", "VERB", "acl:relcl", 2 * level + 1, "PRED"))
    deep.append(Token("sings", "sing", "VERB", "root", 0, "PRED"))
    deep_actions = gold_actions(deep)
    assert deep_actions.report["max_depth"] == 3
    assert deep_actions.report["counts"]["depth_overflow"] == 1
    assert deep_actions.report["counts"]["implicit_closure"] > 0


def test_action_class_weights_reduce_majority_bias_and_keep_unit_mean():
    weights, counts = action_class_weights([["SWAP"] * 100 + ["PUSH"] * 10 + ["POP", "STAY"] * 2])
    assert counts == {"SWAP": 100, "PUSH": 10, "POP": 2, "STAY": 2}
    assert weights["POP"] > weights["PUSH"] > weights["SWAP"]
    assert "STAY" in weights and "EOS" not in weights
    weighted_mean = sum(counts[action] * weights[action] for action in counts) / sum(counts.values())
    assert weighted_mean == pytest.approx(1.0)


def test_st_gumbel_forward_is_hard_backward_is_exact_relaxed_local_ce():
    import torch
    logits = torch.tensor([0.3, -0.1, 0.6, 0.0], dtype=torch.float64, requires_grad=True)
    target, tau = 2, 0.7
    loss, sample, soft = _st_local_ce(logits, target, np.random.default_rng(19), tau)
    np.testing.assert_array_equal(sample.detach().numpy(), sample.detach().numpy().round())
    assert float(sample.detach().sum()) == 1.0
    expected = soft.detach().clone()
    expected[target] -= 1
    expected /= tau
    loss.backward()
    np.testing.assert_allclose(logits.grad.numpy(), expected.numpy(), atol=1e-12)
    assert float(torch.linalg.vector_norm(logits.grad)) > 0
    expected_forward = 0.0 if int(sample.detach().argmax()) == target else -math.log(torch.finfo(torch.float64).tiny)
    assert float(loss.detach()) == expected_forward


def test_local_train_three_seeded_passes_freeze_and_reproducibility():
    config, documents, vectors, first = trained_components(seed=3)
    original_w1 = first.W_1.copy()
    initial_states, initial_actions = first.probabilities(State(vectors, first), DOG)
    np.testing.assert_array_equal(initial_states, np.full(10, 0.1))
    np.testing.assert_array_equal(initial_actions, np.full(4, 0.25))
    report = first.fit(documents)
    second_vectors = FixedVectors(Vocabulary(documents), config)
    second = Automaton(second_vectors, config)
    assert second.fit(documents) == report
    for name in ("W_1", "W_state", "W_act"):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
        assert not getattr(first, name).flags.writeable
    np.testing.assert_array_equal(first.W_1, original_w1)
    assert report["epochs"] == 3 and report["updates"] == 3 * sum(len(doc) + 1 for doc in documents)
    assert all(sorted(order) == list(range(len(documents))) for order in report["document_orders"])
    assert report["weight_delta_norm"]["W_1"] == 0
    assert report["weight_delta_norm"]["W_state"] > 0 and report["weight_delta_norm"]["W_act"] > 0
    assert report["st_hard_max_error"] == 0 and report["st_samples"] == report["updates"]
    assert sum(report["sampled_state_counts"].values()) == report["updates"]
    assert len(report["head_gradient_norms"]) == report["updates"]
    assert any(value > 0 for value in report["head_gradient_norms"])
    assert first.frozen and first.trained and vectors.alpha.flags.writeable
    with pytest.raises(RuntimeError, match="frozen"):
        first.fit(documents)
    with pytest.raises(ValueError):
        first.W_state[0, 0] = 0
    json.dumps(report, allow_nan=False)
    for owner in (first, vectors):
        assert not any(type(value).__module__.startswith("torch") for value in vars(owner).values())


def test_training_rollout_uses_samples_with_gold_prefix_supervision(monkeypatch):
    import ziwago.v2_spec.learning as learning
    config, documents, vectors, automaton = trained_components()
    observed = []
    gold_replay_steps = []
    gold_feature_calls = []
    original = State.advance
    original_gold_features = learning.gold_action_features

    def capture(self, token, *args, **kwargs):
        assert self.automaton._rollout_sample is not None
        assert isinstance(self.h, np.ndarray) and isinstance(self.l, np.ndarray)
        if kwargs:
            assert "forced_action" in kwargs and "predicted_role" in kwargs
            gold_replay_steps.append(self.automaton._rollout_sample)
        else:
            assert not args  # no gold role/action/closure fed into sampled rollout
            observed.append(self.automaton._rollout_sample)
        return original(self, token, *args, **kwargs)

    def capture_gold_features(*args, **kwargs):
        gold_feature_calls.append((args[0], kwargs.get("return_actions", False)))
        return original_gold_features(*args, **kwargs)

    monkeypatch.setattr(learning, "gold_action_features", capture_gold_features)
    monkeypatch.setattr(learning.State, "advance", capture)
    report = automaton.fit(documents)
    assert len(observed) == report["updates"]
    assert len(gold_feature_calls) == len(documents)
    assert all(wants_actions for _, wants_actions in gold_feature_calls)
    assert gold_replay_steps
    assert dict(Counter(role for role, _ in observed)) == report["sampled_state_counts"]
    assert any(action != "SWAP" for _, action in observed)
    assert report["counters"].get("action_constraint_hit", 0) > 0
    assert "causal gold-replayed phi" in report["action_training_context"]
    assert automaton._rollout_sample is None


def test_forward_forward_pairs_change_reservoir_then_train_both_heads():
    _, documents, vectors, automaton = trained_components(learning="ff", seed=2)
    report = automaton.fit(documents)
    assert report["weight_delta_norm"]["W_1"] > 0
    assert report["weight_delta_norm"]["W_state"] > 0
    assert report["weight_delta_norm"]["W_act"] > 0
    assert len(report["ff_corruption_pairs"]) == report["updates"]
    assert all(positive != negative and 0 <= positive < 9 and 0 <= negative < 9
               for positive, negative in report["ff_corruption_pairs"])
    for name in ("W_1", "W_state", "W_act"):
        assert len(report["update_norms"][name]) == report["updates"]
        assert any(value > 0 for value in report["update_norms"][name])
        assert np.all(np.isfinite(getattr(automaton, name)))
    assert not automaton.W_1.flags.writeable
    assert vectors.alpha.flags.writeable
    json.dumps(report, allow_nan=False)


def test_eprop_head_does_not_steal_alpha_learning_from_model():
    _, documents, vectors, automaton = trained_components(learning="eprop")
    before = vectors.alpha.copy()
    automaton.fit(documents)
    np.testing.assert_array_equal(vectors.alpha, before)
    assert vectors.alpha.flags.writeable
    assert automaton.report["weight_delta_norm"]["W_1"] == 0


def test_manual_fit_freezes_without_updates_or_fake_training_metrics():
    _, _, vectors, automaton, _ = components()
    report = automaton.fit([[DOG, SING]])
    assert not automaton.trained and automaton.frozen
    assert automaton.updates == 0 and report["loss_by_epoch"] == []
    assert not automaton.W_1.flags.writeable and vectors.alpha.flags.writeable
    assert report["gold_action_reports"][0]["label_count"] == 3
