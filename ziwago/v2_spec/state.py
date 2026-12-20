"""Causal, NumPy-only context and frame-local valency for Ziwago v2.0."""
from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass, replace
import math

import numpy as np
import yaml

from .config import ACTIONS, ASSETS, CONTENT_ROLES, HARD, INPUTS, NONE, OTHER, ROLES, Config

CONTENT_UPOS = frozenset({"NOUN", "PROPN", "VERB", "ADJ", "ADV", "PRON", "NUM"})
TYPES = ("NOUN", "VERB", "ADJ", "ADV", "PRON", "NUM", "OTHER", "NONE")
STOP = frozenset("also anyway apparently basically certainly clearly fortunately frankly however "
                 "indeed instead likewise meanwhile moreover namely probably really simply therefore "
                 "though thus well perhaps actually".split())
PUSH_ROLES = frozenset({"SUBJ", "PRED", "OBJ", "IOBJ", "MOD", "REL"})
BOUNDARY_WORDS = frozenset({"BOUNDARY", "BOUNDARY_CANDIDATE"})
SURFACE_CONTEXT_WEIGHTS = (0.25, 0.5, 1.0)
# The inherited gate is a PRE-transition state/type permission (§7.1 of v1).
# REL starts an ordinary embedded clause and therefore uses the START row.
# The consumed token's predicted role, not this permission row, owns its evidence.
GATES = np.array([
    [1, 1, 0, 0, 1, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0],
    [1, 0, 1, 1, 1, 1, 0, 0], [1, 0, 1, 1, 1, 0, 0, 0],
    [1, 0, 1, 1, 1, 0, 0, 0], [1, 0, 1, 1, 0, 1, 0, 0],
    [0, 1, 1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 1, 0, 0, 0],
    [1, 1, 0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0],
], dtype=np.int8)
GATES.setflags(write=False)


def _load_markers():
    with (ASSETS / "markers_v2.0.csv").open(encoding="utf-8", newline="") as stream:
        return {row["lemma"]: (frozenset(row["upos"].split("|")),
                               frozenset(row["xpos"].split("|")))
                for row in csv.DictReader(stream)}


MARKERS = _load_markers()


def norm(vector):
    """Euclidean normalization, with an exact zero-vector fixed point."""
    vector = np.asarray(vector, dtype=np.float64)
    magnitude = float(np.linalg.norm(vector))
    if not math.isfinite(magnitude):
        raise ValueError("Cannot normalize non-finite state")
    return vector / magnitude if magnitude else np.zeros_like(vector)


def onehot(value, values=ROLES):
    result = np.zeros(len(values), dtype=np.float64)
    result[values.index(value)] = 1.0
    return result


def surface_context(vectors, words):
    """Order-sensitive, concept-free summary of the last three past surfaces."""
    window = tuple(words[-len(SURFACE_CONTEXT_WEIGHTS):])
    if not window:
        return np.zeros(vectors.config.d_embedding, dtype=np.float64)
    weights = SURFACE_CONTEXT_WEIGHTS[-len(window):]
    return norm(sum(weight * vectors.word(word) for weight, word in zip(weights, window)))


@dataclass(frozen=True)
class Token:
    text: str
    lemma: str
    upos: str
    deprel: str = "dep"
    head: int = 0
    role: str = "MOD"
    xpos: str = ""


EOS_TOKEN = Token("EOS", "EOS", "X", role="EOS")


def input_class(token):
    """Lexical classification only: dependency labels/heads/roles are never read."""
    lemma = token.lemma.lower()
    if token.text in HARD or token.text in BOUNDARY_WORDS:
        return "PUNCT"
    if token.text == "EOS":
        return "OTHER"  # EOS is handled before the nine-class table.
    if lemma in {"not", "never", "no"}:
        return "NEG"
    if lemma in STOP:
        return "OTHER"
    tags = MARKERS.get(lemma)
    marker = tags is not None and (token.upos in tags[0] or token.xpos in tags[1])
    if token.upos in {"ADJ", "ADV"}:
        return "MOD"
    if token.upos == "VERB":
        return "VERB"
    if token.upos in {"NOUN", "PROPN", "PRON", "NUM"} and not marker:
        return "NP"
    if token.upos == "AUX":
        return "AUX"
    if marker:
        return "COMP"
    if token.upos == "ADP":
        return "PREP"
    return "OTHER"  # A comma is deliberately not PUNCT in this table.


class Vocabulary:
    """Train-ranked slots; unoccupied content slots never acquire fake concepts."""

    def __init__(self, documents):
        lexical = {}
        counts = Counter()
        for document in documents:
            for token in document:
                lexical.setdefault(token.text, Token(token.text, token.lemma, token.upos,
                                                       xpos=getattr(token, "xpos", "")))
                if token.upos in CONTENT_UPOS and token.text not in BOUNDARY_WORDS | {"EOS"}:
                    counts[token.lemma, token.upos] += 1
        ranked = sorted(counts, key=lambda item: (-counts[item], item))[:256]
        self.concepts = tuple(ranked) + (None,) * (256 - len(ranked)) + (
            ("OTHER", "OTHER"), ("NONE", "NONE"))
        self.concept_ids = {concept: i for i, concept in enumerate(ranked)}
        special = {"UNK": Token("UNK", "UNK", "X"),
                   "PUNCT": Token("PUNCT", "PUNCT", "PUNCT"),
                   "EOS": replace(EOS_TOKEN, role="MOD"),
                   "BOUNDARY": Token("BOUNDARY", "BOUNDARY", "PUNCT")}
        self.words = tuple(special) + tuple(sorted(set(lexical) - set(special)))
        # Never expose a cached gold role/head/deprel as an inference candidate.
        self.tokens = {word: lexical.get(word, special.get(word)) for word in self.words}
        self.word_ids = {word: i for i, word in enumerate(self.words)}
        self.train_concepts = frozenset(counts)
        self.train_lemmas = frozenset(lemma for lemma, _ in counts)

    def concept(self, token):
        if token.upos not in CONTENT_UPOS or token.text in BOUNDARY_WORDS | {"EOS"}:
            return NONE
        return self.concept_ids.get((token.lemma, token.upos), OTHER)

    def word_id(self, token):
        if isinstance(token, str):
            return self.word_ids.get(token, 0)
        return self.word_ids.get(token.text, self.word_ids["PUNCT"] if token.upos == "PUNCT" else 0)

    def concept_type(self, concept):
        if not isinstance(concept, (int, np.integer)) or not 0 <= concept <= NONE:
            raise ValueError(f"Concept outside fixed slots: {concept!r}")
        item = self.concepts[int(concept)]
        if item is None:
            return "OTHER"
        return "NOUN" if item[1] == "PROPN" else item[1]

    def gate(self, role, concept):
        return int(GATES[ROLES.index(role), TYPES.index(self.concept_type(concept))])


class FixedVectors:
    """All projections are fixed; only alpha may be learned by the e-prop owner."""

    def __init__(self, vocabulary, config):
        self.vocabulary, self.config = vocabulary, config
        self.seed = config.seed
        rng = np.random.default_rng(config.seed)

        def matrix(rows, columns):
            values = rng.normal(0.0, math.sqrt(1.0 / columns), (rows, columns))
            values /= np.linalg.norm(values, axis=0, keepdims=True)
            values.setflags(write=False)
            return values

        self.W_E = matrix(128, 192)
        self.W_x = matrix(256, 128)
        self.P_l = matrix(64, 384)
        self.P_h = matrix(64, 256)
        self.P = matrix(128, 146)
        self.e_w = matrix(64, len(vocabulary.words)).T
        self.E_r = matrix(64, len(ROLES)).T
        self.E_in = matrix(64, len(INPUTS)).T
        self.E_c = matrix(64, 258).T
        self.e_r, self.e_c = self.E_r, self.E_c
        basis, _ = np.linalg.qr(rng.normal(size=(256, len(CONTENT_ROLES))))
        self.rho_r = basis.T.copy()
        self.rho_r.setflags(write=False)
        fraction = (config.lambda_init - config.lambda_min) / (config.lambda_max - config.lambda_min)
        self.alpha = np.full(256, math.log(fraction / (1.0 - fraction)))

    @property
    def lambdas(self):
        # Stable sigmoid without overflow, even for an extreme learned alpha.
        sigmoid = np.exp(-np.logaddexp(0.0, -self.alpha))
        return self.config.lambda_min + (self.config.lambda_max - self.config.lambda_min) * sigmoid

    def word(self, token):
        return self.e_w[self.vocabulary.word_id(token)]

    def concept(self, concept):
        self.vocabulary.concept_type(concept)  # reject negative indexing and unused magic values
        return self.E_c[int(concept)]

    def event(self, token, role, concept):
        return norm(self.W_E @ np.concatenate((self.word(token), self.E_r[ROLES.index(role)],
                                               self.concept(concept))))

    def input(self, token, concept=None):
        concept = self.vocabulary.concept(token) if concept is None else concept
        return norm(self.W_x @ np.concatenate((self.word(token), self.concept(concept))))

    def bind(self, role, filler):
        rho = self.rho_r[CONTENT_ROLES.index(role)]
        return np.fft.irfft(np.fft.rfft(rho) * np.fft.rfft(filler), n=256)

    def unbind(self, role, buffer):
        spectrum = np.fft.rfft(self.rho_r[CONTENT_ROLES.index(role)])
        inverse = spectrum.conj() / np.maximum(np.abs(spectrum) ** 2, np.finfo(float).eps)
        return norm(np.fft.irfft(np.fft.rfft(buffer) * inverse, n=256))


class Valency:
    def __init__(self, config):
        self.config = config
        data = yaml.safe_load((ASSETS / "valency_v2.0.yaml").read_text(encoding="utf-8"))
        self.predicates = data["predicates"]
        self.fallback = data["fallback"]
        for entry in (*self.predicates.values(), self.fallback):
            if not isinstance(entry["required"], dict) or not entry["required"]:
                raise ValueError("Valency requires a nonempty role-to-weight map")
            if any(role not in CONTENT_ROLES or not 0 < weight <= 1
                   for role, weight in entry["required"].items()):
                raise ValueError("Invalid valency role/weight")
            if not entry["eos_states"] or not set(entry["eos_states"]) <= set(ROLES):
                raise ValueError("Invalid valency EOS states")

    def entry(self, predicate):
        return self.predicates.get(predicate, self.fallback)

    def coverage(self, state):
        if state.predicate is None:
            return 0.0
        required = self.entry(state.predicate)["required"]
        evidence = state.n_r
        role_coverages = [float(np.exp(-np.logaddexp(
            0.0, -(weight * (evidence.get(role, 0.0) - self.config.theta_role))
            / self.config.kappa_v))) for role, weight in required.items()]
        return float(math.prod(role_coverages))

    def valid(self, state):
        if state.predicate is None or state.p != 0:
            return False
        entry = self.entry(state.predicate)
        if state.r not in entry["eos_states"]:
            return False
        if state.r != "BOUNDARY" and not entry.get("allows_eos_after", False):
            return False
        if self.config.eos == "hard":
            return set(entry["required"]).issubset(state.filled)
        return self.coverage(state) >= self.config.theta_v


class State:
    """C_t precedes its token. key()/phi() never reset or consume that token.

    POP happens before consumption: the closure delimiter belongs to the restored
    frame. h/a/history are global; predicate, evidence, length and B are local.
    Boundary reset is delayed until the decoder chooses a non-EOS successor.
    """

    def __init__(self, vectors, automaton, config=None, retrieval_only=False):
        self.vectors, self.automaton = vectors, automaton
        self.retrieval_only = retrieval_only
        self.config = vectors.config if config is None else config
        self.vocabulary = vectors.vocabulary
        self.valency = Valency(self.config)
        self.counters = Counter()
        self.absolute_pos = 0
        self.p = 0
        self.a = np.ones(258)
        self._frames = []
        self._clear_context()

    def _clear_frame(self):
        self.B = np.zeros(256)
        self.predicate = None
        self.predicate_seen = False
        self.filled = set()
        self.role_depletion = Counter()
        self.length = 0

    def _clear_context(self):
        self.r, self.p = "START", 0
        self.S = np.tile(self.vectors.E_r[ROLES.index("START")], (4, 1))
        self._frames.clear()
        self.h = np.zeros(256)
        self.l = np.zeros((3, 128))
        self.surface_words = []
        self.last_action = "STAY"
        self.boundary_pending = False
        self._clear_frame()

    @property
    def n_r(self):
        denominator = -math.expm1(-self.config.eta_dep)
        return {role: min(1.0, max(0.0, self.role_depletion[role] / denominator))
                for role in CONTENT_ROLES}

    def _stack_features(self):
        return np.concatenate((onehot(self.last_action, ACTIONS), np.eye(4)[self.p]))

    def key(self):
        # Preserve literal lexical identity alongside the VSA event summary.
        # The event projection alone is noisy and can collapse distinct local
        # prefixes (notably the same role/event after different surface words).
        local = norm(self.vectors.P_l @ self.l.ravel()
                     + surface_context(self.vectors, self.surface_words))
        context = self.h + self.B if self.config.hrr_enabled else self.h
        pool = self.vectors.P_h @ context
        if self._frames:
            parent = self._frames[-1]
            parent_role = self.vectors.E_r[ROLES.index(parent["r"])]
            parent_binding = (self.vectors.P_h @ parent["B"] if self.config.hrr_enabled
                              else np.zeros(64))
            parent_surface = surface_context(self.vectors, parent.get("surface_words", ()))
            parent_context = norm(parent_role + parent_binding + parent_surface)
            pool = pool + parent_context
        pool = norm(pool)
        structural = np.zeros(18) if self.retrieval_only else np.concatenate((onehot(self.r), self._stack_features()))
        return norm(self.vectors.P @ np.concatenate((structural, local, pool)))

    def phi(self, token):
        """Build the causal feature for the current token before its transition."""
        parent_role = (onehot(self._frames[-1]["r"]) if self._frames
                       else np.zeros(len(ROLES)))
        parent_predicate = bool(self._frames and self._frames[-1]["predicate_seen"])
        predicate_context = np.asarray([self.predicate_seen, parent_predicate],
                                       dtype=np.float64)
        return np.concatenate((self.vectors.E_r[ROLES.index(self.r)],
                               self.vectors.E_in[INPUTS.index(input_class(token))],
                               self.vectors.word(token),
                               self._stack_features(), norm(self.vectors.P_l @ self.l.ravel()),
                               parent_role, predicate_context,
                               surface_context(self.vectors, self.surface_words)))

    def unbind(self, role):
        return self.vectors.unbind(role, self.B)

    def reset(self, eos=False):
        if self.p > 0 and not eos:
            self.counters["invalid_boundary_reset"] += 1
            return False
        self.a = np.ones(258) if eos else np.minimum(1.0, self.a + self.config.rho_rec)
        self.a[[OTHER, NONE]] = 1.0
        self._clear_context()
        if eos:
            self.absolute_pos = 0
        self.counters["eos_reset" if eos else "boundary_reset"] += 1
        return True

    def prepare_next(self):
        """Call only after choosing a non-EOS token; idempotent by construction."""
        if self.boundary_pending:
            return self.reset()
        return False

    def _constrain_action(self, action, token, closure_ready):
        original = action
        if not self.config.stack_enabled and action in {"PUSH", "POP"}:
            action = "SWAP" if action == "PUSH" else "STAY"
            self.counters["stack_disabled_action"] += 1
        elif action == "PUSH":
            if self.p >= self.config.d_max - 1:
                action = "SWAP"
                self.counters["stack_overflow"] += 1
            elif input_class(token) != "COMP" or self.r not in PUSH_ROLES:
                action = "SWAP"
        elif action == "POP" and (self.p == 0 or not closure_ready):
            action = "STAY"
            if self.p == 0:
                self.counters["stack_underflow"] += 1
        if action != original:
            self.counters["action_constraint_hit"] += 1
            self.counters[f"constrained_{original}_to_{action}"] += 1
        return action

    def _apply_action(self, role, action):
        if action == "PUSH":
            self.S[self.p] = self.vectors.E_r[ROLES.index(self.r)]
            self._frames.append({"r": self.r, "B": self.B.copy(), "predicate": self.predicate,
                                 "predicate_seen": self.predicate_seen,
                                 "filled": self.filled.copy(), "role_depletion": self.role_depletion.copy(),
                                 "length": self.length,
                                 # The opener has not yet been appended to the
                                 # child history; preserve the complete parent
                                 # prefix as it stood before consuming it.
                                 "surface_words": list(self.surface_words)})
            self.p += 1
            self.r = "REL"
            self._clear_frame()
            self.surface_words = []
        elif action == "POP":
            self.p -= 1
            parent = self._frames.pop()
            self.r, self.B, self.predicate = parent["r"], parent["B"], parent["predicate"]
            self.predicate_seen = parent["predicate_seen"]
            self.filled, self.role_depletion = parent["filled"], parent["role_depletion"]
            self.length = parent["length"]
            self.surface_words = list(parent.get("surface_words", ()))
            self.S[self.p] = self.vectors.E_r[ROLES.index("START")]
        elif action == "SWAP":
            self.r = role
        # STAY deliberately retains the register as well as the stack.
        self.last_action = action

    def advance(self, token, predicted_role=None, predicted_concept=None, boundary=None,
                forced_action=None, closure=None, predicted_state_role=None):
        if token.text == "EOS":
            coverage = self.valency.coverage(self)
            if self.p:
                self.counters["eos_with_nonempty_stack"] += 1
            self.reset(eos=True)
            return {"next_role": "EOS", "role": "EOS", "action": "STAY", "depleted": False,
                    "depletion_amount": 0.0, "significant": False, "coverage": coverage, "boundary": False}
        self.prepare_next()
        if self.retrieval_only:
            self.surface_words = [*self.surface_words[-2:], token.text]
            decay = self.vectors.lambdas
            self.h = norm(decay * np.roll(self.h, -1) + (1.0 - decay) * self.vectors.input(token, NONE))
            self.l = np.vstack((self.l[1:], self.vectors.event(token, "START", NONE)))
            self.length += 1
            self.absolute_pos += 1
            self.boundary_pending = token.text in HARD or token.text in BOUNDARY_WORDS
            self.counters["boundary_detected"] += int(self.boundary_pending)
            return {"next_role": "START", "role": "START", "action": "STAY", "depleted": False,
                    "depletion_amount": 0.0, "significant": True, "coverage": 0.0,
                    "boundary": self.boundary_pending}
        event_role = predicted_role
        if event_role is not None and event_role not in ROLES:
            raise ValueError(f"Unknown predicted role {event_role!r}")
        lexical_concept = self.vocabulary.concept(token)
        concept = lexical_concept if predicted_concept is None else predicted_concept
        self.vocabulary.concept_type(concept)
        is_boundary = (token.text in HARD or token.text in BOUNDARY_WORDS) if boundary is None else bool(boundary)
        pre_depth, old_role = self.p, self.r
        closure_signal = (token.text == "," or is_boundary) if closure is None else bool(closure)
        # Clause closure is structural, not a valency judgment. The action
        # head may close a child at an implicit boundary once that frame has a
        # predicate; EOS remains responsible for enforcing valency coverage.
        can_close = bool(self.p > 0 and self.predicate_seen)

        # (1) Transition reads C_t, never token.role or predicted_role as its input state.
        next_role, action = self.automaton.predict(self, token)
        if predicted_state_role is not None:
            if predicted_state_role not in ROLES:
                raise ValueError(f"Unknown predicted state role {predicted_state_role!r}")
            next_role = predicted_state_role
        if next_role not in ROLES:
            raise ValueError(f"Unknown automaton role {next_role!r}")
        action = action if forced_action is None else forced_action
        if action not in ACTIONS:
            raise ValueError(f"Unknown stack action {action!r}")
        event_role = next_role if event_role is None else event_role
        action = self._constrain_action(action, token, can_close)
        if action == "POP" and not closure_signal:
            self.counters["implicit_pop"] += 1
        # Action selection uses the pre-consumption prefix. PUSH changes the
        # lexical history owner to the child; POP restores the parent history.
        self._apply_action(next_role, action)
        if action == "PUSH":
            self._frames[-1]["surface_words"] = [*self._frames[-1]["surface_words"][-2:], token.text]
        self.surface_words = [*self.surface_words[-2:], token.text]
        self.counters[f"action_{action}"] += 1
        # The resumed frame is the pre-token permission context following a POP.
        gate_role = self.r if action == "POP" else old_role
        real_concept = self.vocabulary.concept_type(concept) not in {"NONE", "OTHER"}
        lexical_content = self.vocabulary.concept_type(lexical_concept) not in {"NONE", "OTHER"}
        lexical_gate = token.lemma.lower() not in STOP and token.upos != "PUNCT"
        permission = bool(self.vocabulary.gate(gate_role, lexical_concept))
        significant = bool(lexical_gate and real_concept and event_role in CONTENT_ROLES
                           and self.vocabulary.gate(gate_role, concept))

        # (2) Debit the actual word's slot, not a hallucinated predicted concept.
        amount = 0.0
        if lexical_gate and lexical_content and real_concept and permission and event_role in CONTENT_ROLES:
            before = float(self.a[lexical_concept])
            if self.config.depletion == "soft":
                self.a[lexical_concept] *= math.exp(-self.config.eta_dep)
            elif self.config.depletion == "hard":
                self.a[lexical_concept] = 0.0
            amount = before - float(self.a[lexical_concept])

        # (3) Context input contains word/concept, never a gold dependency annotation.
        x = self.vectors.input(token, concept)
        decay = self.vectors.lambdas
        self.h = norm(decay * np.roll(self.h, -1) + (1.0 - decay) * x)
        if significant and self.config.hrr_enabled:
            self.B = norm(self.B + self.vectors.bind(event_role, x))

        # (4) Only significant events enter the last-three-event buffer.
        if significant:
            self.l = np.vstack((self.l[1:], self.vectors.event(token, event_role, concept)))

        # (5) Frame-local ACTUAL debit evidence: child reuse cannot inflate a parent.
        if amount > 0:
            self.role_depletion[event_role] += amount
        self.filled = {role for role, value in self.n_r.items() if value >= self.config.theta_role}
        self.length += 1
        self.absolute_pos += 1
        if token.upos in {"VERB", "AUX"}:
            self.predicate_seen = True
        if token.upos == "VERB":
            self.predicate = token.lemma
            if token.lemma not in self.valency.predicates:
                self.counters["fallback_valency"] += 1
        coverage = self.valency.coverage(self)

        # (6) Keep a closing top-level context for exactly the next EOS decision.
        accepted_boundary = False
        if is_boundary:
            if pre_depth > 0 or self.p > 0:
                self.counters["invalid_boundary_reset"] += 1
            else:
                self.r = "BOUNDARY"
                self.boundary_pending = True
                accepted_boundary = True
                self.counters["boundary_detected"] += 1
        return {"next_role": self.r, "role": self.r, "automaton_role": next_role,
                "event_role": event_role, "action": action, "depleted": amount > 0,
                "depletion_amount": amount, "significant": significant, "coverage": coverage,
                "boundary": accepted_boundary, "boundary_requested": is_boundary,
                "closure_signal": closure_signal, "closure_ready": can_close}

    def snapshot(self):
        """JSON-safe trace, excluding projections and full vectors."""
        return {"r": self.r, "p": self.p, "stack_roles": [frame["r"] for frame in self._frames],
                "predicate": self.predicate, "predicate_seen": self.predicate_seen,
                "filled": sorted(self.filled),
                "role_depletion": dict(self.role_depletion), "n_r": self.n_r,
                "length": self.length, "absolute_pos": self.absolute_pos,
                "last_action": self.last_action, "boundary_pending": self.boundary_pending,
                "h_norm": float(np.linalg.norm(self.h)), "B_norm": float(np.linalg.norm(self.B)),
                "event_norms": [float(np.linalg.norm(event)) for event in self.l],
                "depleted_concepts": {str(i): float(value) for i, value in enumerate(self.a) if value < 1.0},
                "coverage": self.valency.coverage(self), "counters": dict(self.counters)}
