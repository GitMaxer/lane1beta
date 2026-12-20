"""Fixed vector state and local role transitions for the isolated v1.0 reference."""
from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).with_name("assets")
ROLES = ("START", "SUBJ", "PRED", "OBJ", "IOBJ", "MOD", "NEG", "BOUNDARY", "EOS")
CONTENT_ROLES = frozenset({"SUBJ", "PRED", "OBJ", "IOBJ", "MOD", "NEG"})
TYPES = ("NOUN", "VERB", "ADJ", "ADV", "PRON", "NUM", "OTHER", "NONE")
NONE, OTHER = -1, 255
CONTENT_UPOS = frozenset({"NOUN", "PROPN", "VERB", "ADJ", "ADV", "PRON", "NUM"})
STOP = frozenset("also anyway apparently basically certainly clearly fortunately frankly however indeed instead likewise meanwhile moreover namely probably really simply therefore though thus well perhaps actually".split())
HARD = frozenset({".", "?", "!", ";"})
GATES = np.array([
    [1, 1, 0, 0, 1, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0],
    [1, 0, 1, 1, 1, 1, 0, 0], [1, 0, 1, 1, 1, 0, 0, 0],
    [1, 0, 1, 1, 1, 0, 0, 0], [1, 0, 1, 1, 0, 1, 0, 0],
    [0, 1, 1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0],
], dtype=np.int8)
GATES.setflags(write=False)


def norm(vector):
    vector = np.asarray(vector, dtype=np.float64)
    length = np.linalg.norm(vector)
    return vector / length if length else np.zeros_like(vector)


def roll_left(vector, k=1):
    if not 0 <= k <= 31:
        raise ValueError("v1.0 Roll distance must be in [0,31]")
    return np.roll(vector, -k)


def onehot(role):
    result = np.zeros(9)
    result[ROLES.index(role)] = 1.0
    return result


@dataclass(frozen=True)
class Token:
    text: str
    lemma: str
    upos: str
    deprel: str = "dep"
    head: int = 0
    role: str = "MOD"


EOS_TOKEN = Token("EOS", "EOS", "X", role="EOS")


class Vocabulary:
    def __init__(self, documents):
        tokens = [token for document in documents for token in document]
        counts = Counter((t.lemma, t.upos) for t in tokens if t.upos in CONTENT_UPOS)
        ranked = sorted(counts, key=lambda c: (-counts[c], c))
        if len(ranked) < 255:
            raise ValueError(f"Need at least 255 distinct train concepts, got {len(ranked)}")
        self.concepts = tuple(ranked[:255]) + (("OTHER", "OTHER"),)
        self.concept_ids = {concept: i for i, concept in enumerate(self.concepts)}
        self.words = ("UNK", "PUNCT", "EOS", "BOUNDARY") + tuple(sorted(
            {t.text for t in tokens if t.upos != "PUNCT"} - {"UNK", "PUNCT", "EOS", "BOUNDARY"}))
        self.word_ids = {word: i for i, word in enumerate(self.words)}
        self.train_lemmas = frozenset(t.lemma for t in tokens if t.upos in CONTENT_UPOS)
        self.train_concepts = frozenset(counts)

    def concept(self, token):
        if token.upos not in CONTENT_UPOS or token.text in {"EOS", "BOUNDARY"}:
            return NONE
        return self.concept_ids.get((token.lemma, token.upos), OTHER)

    def word_id(self, token):
        return self.word_ids.get("PUNCT" if token.upos == "PUNCT" else token.text, 0)

    def concept_type(self, concept):
        if concept == NONE:
            return "NONE"
        upos = self.concepts[concept][1]
        return "NOUN" if upos == "PROPN" else upos

    def gate(self, role, concept):
        return int(GATES[ROLES.index(role), TYPES.index(self.concept_type(concept))])

    def shares(self, documents):
        tokens = [t for doc in documents for t in doc]
        content = [t for t in tokens if t.upos in CONTENT_UPOS]
        concepts = [self.concept(t) for t in tokens]
        return {
            "OTHER_share": sum(c == OTHER for c in concepts) / max(1, len(tokens)),
            "NONE_share": sum(c == NONE for c in concepts) / max(1, len(tokens)),
            "lemma_oov": sum(t.lemma not in self.train_lemmas for t in content) / max(1, len(content)),
            "lemma_upos_oov": sum((t.lemma, t.upos) not in self.train_concepts for t in content) / max(1, len(content)),
        }


class FixedVectors:
    def __init__(self, vocabulary, seed):
        self.vocabulary, self.seed = vocabulary, seed
        rng = np.random.default_rng(seed)

        def matrix(rows, columns):
            values = rng.normal(0.0, np.sqrt(1.0 / columns), (rows, columns))
            values /= np.linalg.norm(values, axis=0, keepdims=True)
            values.setflags(write=False)
            return values

        self.W_E = matrix(32, 96)
        self.P_l = matrix(32, 96)
        self.P_A = matrix(128, 41)
        self.P_B = matrix(128, 73)
        self.P_C = matrix(128, 105)
        self.W_A = matrix(32, 256)
        self.e_w = matrix(32, len(vocabulary.words)).T
        self.e_r = matrix(32, 10).T
        self.e_c = matrix(32, 257).T

    def word(self, token):
        return self.e_w[self.vocabulary.word_id(token)]

    def concept(self, concept):
        return self.e_c[256 if concept == NONE else concept]

    def event(self, token, role, concept):
        role_id = 9 if role == "SURFACE" else ROLES.index(role)
        return norm(self.W_E @ np.concatenate((self.word(token), self.e_r[role_id], self.concept(concept))))

    def phi(self, role, token, concept):
        return np.concatenate((onehot(role), self.word(token), self.concept(concept)))


def input_class(token, stop_enabled=True):
    if stop_enabled and token.lemma.lower() in STOP:
        return "OTHER"
    if token.text in HARD:
        return "PUNCT"
    if token.lemma.lower() in {"not", "never", "no"}:
        return "NEG"
    if token.upos in {"ADJ", "ADV"}:
        return "MOD"
    if token.upos == "VERB":
        return "VERB"
    if token.upos in {"NOUN", "PROPN", "PRON", "NUM"}:
        return "NP"
    if token.upos == "AUX":
        return "AUX"
    if token.upos == "ADP":
        return "PREP"
    return "OTHER"


class ManualAutomaton:
    def __init__(self, stop_enabled=True):
        with (ASSETS / "t_manual_v1.0.csv").open(encoding="utf-8", newline="") as stream:
            self.table = {(row["state"], row["input_class"]): row["next_state"] for row in csv.DictReader(stream)}
        self.stop_enabled = stop_enabled
        self.transition_calls = 0

    def transition(self, role, token, concept=NONE):
        self.transition_calls += 1
        if token.text == "EOS":
            return "EOS"
        return self.table[role, input_class(token, self.stop_enabled)]


class TrainedAutomaton:
    def __init__(self, vectors):
        self.vectors = vectors
        rng = np.random.default_rng(vectors.seed)
        self.W_1 = rng.normal(0, np.sqrt(1 / 73), (64, 73))
        self.W_2 = rng.normal(0, np.sqrt(1 / 64), (9, 64))
        self.frozen = False
        self.updates = 0
        self.transition_calls = 0

    def transition(self, role, token, concept=NONE):
        self.transition_calls += 1
        hidden = np.maximum(self.W_1 @ self.vectors.phi(role, token, concept), 0)
        return ROLES[int(np.argmax(self.W_2 @ hidden))]

    def fit(self, transitions):
        if self.frozen:
            raise RuntimeError("The local automaton is frozen after train")
        if not transitions:
            raise ValueError("Local automaton training requires transitions")
        initial = (self.W_1.copy(), self.W_2.copy())
        weight_norms = [{"W_1": float(np.linalg.norm(self.W_1)),
                         "W_2": float(np.linalg.norm(self.W_2))}]
        features = np.stack([self.vectors.phi(role, token, concept)
                             for role, token, concept, _ in transitions])
        targets = [ROLES.index(target) for _, _, _, target in transitions]
        losses = []
        for _ in range(20):
            epoch_loss = 0.0
            for phi, target in zip(features, targets):
                pre = self.W_1 @ phi
                hidden = np.maximum(pre, 0)
                logits = self.W_2 @ hidden
                probabilities = np.exp(logits - logits.max())
                probabilities /= probabilities.sum()
                epoch_loss -= float(np.log(max(probabilities[target], 1e-300)))
                delta = probabilities.copy()
                delta[target] -= 1.0
                grad2 = np.outer(delta, hidden)
                grad1 = np.outer((self.W_2.T @ delta) * (pre > 0), phi)
                scale = min(1.0, 1.0 / max(np.sqrt(np.sum(grad1 ** 2) + np.sum(grad2 ** 2)), 1e-300))
                self.W_1 -= 1e-2 * scale * grad1
                self.W_2 -= 1e-2 * scale * grad2
                self.updates += 1
            losses.append(epoch_loss / len(transitions))
            weight_norms.append({"W_1": float(np.linalg.norm(self.W_1)),
                                 "W_2": float(np.linalg.norm(self.W_2))})
        self.frozen = True
        self.W_1.setflags(write=False)
        self.W_2.setflags(write=False)
        predicted = Counter(self.transition(role, token, concept)
                            for role, token, concept, _ in transitions)
        return {"loss_by_epoch": losses, "updates": self.updates, "epochs": 20,
                "batch": 1, "learning_rate": 1e-2, "gradient_clip": 1.0,
                "loss_halved": bool(losses[-1] <= losses[0] / 2),
                "weight_norms_initial_and_epochs": weight_norms,
                "weight_delta_norm": {"W_1": float(np.linalg.norm(self.W_1 - initial[0])),
                                      "W_2": float(np.linalg.norm(self.W_2 - initial[1]))},
                "train_predicted_role_counts": dict(predicted),
                "train_unique_predicted_roles": len(predicted),
                "order": "source document/token order, repeated without shuffle",
                "initialization": "Normal(0,1/n_in), variance convention", "bptt": False}


class State:
    def __init__(self, vectors, automaton=None, stop_enabled=True):
        self.vectors = vectors
        self.vocabulary = vectors.vocabulary
        self.automaton = automaton if automaton is not None else ManualAutomaton(stop_enabled)
        self.stop_enabled = stop_enabled
        self.absolute_pos = 0
        self.reset()

    def reset(self):
        self.boundary_pending = False
        self.r = "START"
        self.h = np.zeros(32)
        self.a = np.ones(256)
        self.l = np.zeros((3, 32))
        self.surface = np.zeros((3, 32))
        self.surface_words = []
        self.filled = set()
        self.predicate = None
        self.length = 0

    def key(self, baseline):
        local = norm(self.vectors.P_l @ self.l.ravel())
        if baseline == "A":
            return norm(self.vectors.P_A @ np.concatenate((onehot(self.r), local)))
        if baseline == "B":
            return norm(self.vectors.P_B @ np.concatenate((onehot(self.r), self.h, local)))
        if baseline == "C":
            intent = norm(self.vectors.W_A @ self.a)
            return norm(self.vectors.P_C @ np.concatenate((onehot(self.r), self.h, intent, local)))
        raise ValueError(f"Unknown baseline {baseline!r}")

    def advance(self, token, predicted_role=None, predicted_concept=None, boundary=None):
        if token.text == "EOS":
            self.reset()
            return {"role": "EOS", "depleted": False, "significant": False, "boundary": False}
        if self.boundary_pending and token.upos != "PUNCT":
            self.reset()
        old_role = self.r
        current_concept = self.vocabulary.concept(token)
        concept = current_concept if predicted_concept is None else predicted_concept
        next_role = self.automaton.transition(old_role if predicted_role is None else predicted_role, token, concept)
        event_role = next_role if predicted_role is None else predicted_role
        significant = (not self.stop_enabled or token.lemma.lower() not in STOP) and concept not in (NONE, OTHER) and event_role not in ("BOUNDARY", "EOS")
        event = self.vectors.event(token, event_role, concept) if significant else np.zeros(32)
        self.h = norm(0.8 * roll_left(self.h) + 0.2 * event)
        if significant:
            self.l = np.vstack((self.l[1:], event))
        self.surface = np.vstack((self.surface[1:], self.vectors.event(token, "SURFACE", NONE)))
        self.surface_words = (self.surface_words + [token])[-3:]
        depleted = (current_concept not in (NONE, OTHER) and concept not in (NONE, OTHER)
                    and self.vocabulary.gate(old_role, current_concept) == 1 and self.a[current_concept] > 0)
        if depleted:
            self.a[current_concept] = 0.0
        if self.vocabulary.concept_type(current_concept) not in {"NONE", "OTHER"} and event_role in CONTENT_ROLES:
            self.filled.add(event_role)
        self.r = next_role
        self.length += 1
        self.absolute_pos += 1
        if token.upos == "VERB":
            self.predicate = token.lemma
        is_boundary = token.text in HARD if boundary is None else bool(boundary)
        if is_boundary or self.boundary_pending:
            self.r = "BOUNDARY"
            self.boundary_pending = True
        return {"role": self.r, "automaton_role": next_role, "event_role": event_role,
                "depleted": bool(depleted), "significant": bool(significant),
                "boundary": is_boundary}

    def eos_context(self):
        return {"state": self.r, "predicate": self.predicate,
                "filled": self.filled, "length": self.length}


class LegacyPositionalKey:
    def __init__(self, vectors):
        import torch
        import torch.nn.functional as functional
        generator = torch.Generator().manual_seed(vectors.seed)
        self.pos_phase_vecs = functional.normalize(torch.randn(64, 64, generator=generator), dim=-1).numpy()
        self.w_basal_branch = (functional.normalize(torch.randn(256, 8192, generator=generator), dim=0) * 2.5).numpy()
        self.words = functional.normalize(torch.randn(len(vectors.vocabulary.words), 64, generator=generator), dim=-1).numpy()
        self.q_vec = functional.normalize(torch.randn(64, generator=generator), dim=0).numpy()
        self.vocabulary = vectors.vocabulary
        for array in (self.pos_phase_vecs, self.w_basal_branch, self.words, self.q_vec):
            array.setflags(write=False)

    def __call__(self, state):
        history = [np.zeros(64, dtype=np.float32)] * (3 - len(state.surface_words))
        history += [self.words[self.vocabulary.word_id(token)] for token in state.surface_words]
        previous2, previous1, current = history
        phase = self.pos_phase_vecs[min(state.absolute_pos, 63)]
        query = self.q_vec
        inputs = np.concatenate((
            np.roll(previous1, 2) * np.roll(current, 1) * phase * query,
            np.roll(previous2, 3) * np.roll(current, 1) * np.roll(query, 4),
            current * phase * np.roll(query, 2),
            np.roll(previous1, 1) * phase * query,
        ))
        length = np.linalg.norm(inputs)
        inputs = inputs / length if length else inputs
        raw = np.maximum(inputs @ self.w_basal_branch, 0)
        indices = np.lexsort((np.arange(8192), -raw))[:32]
        sparse = np.zeros_like(raw)
        sparse[indices] = raw[indices] ** 2
        length = np.linalg.norm(sparse)
        return sparse / length if length else sparse
