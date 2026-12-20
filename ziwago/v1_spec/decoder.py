"""Greedy field votes, gated depletion, and valency-constrained EOS."""
from __future__ import annotations

import math

import numpy as np
import yaml

from .memory import Retrieval, gold_fields
from .state import ASSETS, CONTENT_ROLES, EOS_TOKEN, HARD, NONE, OTHER, State, norm, onehot


class Valency:
    def __init__(self):
        data = yaml.safe_load((ASSETS / "valency_v1.0.yaml").read_text(encoding="utf-8"))
        self.predicates = data["predicates"]
        self.fallback = data["fallback"]

    def entry(self, predicate):
        return self.predicates.get(predicate, self.fallback)

    def valid_eos(self, state):
        context = state.eos_context()
        if context["predicate"] is None:
            return False
        entry = self.entry(context["predicate"])
        return (context["state"] in entry["eos_states"]
                and set(entry["required"]).issubset(context["filled"])
                and context["length"] <= 32)

    def gold_ready(self, document, position, vocabulary):
        prefix = document[:position]
        while prefix and prefix[-1].upos == "PUNCT":
            prefix = prefix[:-1]
        start = max((i + 1 for i, t in enumerate(prefix) if t.text in HARD), default=0)
        clause = prefix[start:]
        verbs = [t.lemma for t in clause if t.upos == "VERB"]
        filled = {t.role for t in clause if t.role in CONTENT_ROLES
                  and vocabulary.concept_type(vocabulary.concept(t)) not in {"NONE", "OTHER"}}
        return bool(verbs) and set(self.entry(verbs[-1])["required"]).issubset(filled)


class Decoder:
    def __init__(self, memory, vectors, automaton, key_function, baseline, gamma=10.0, use_idf=False,
                 use_eos_gate=False):
        self.gamma = gamma
        self.use_idf = use_idf
        self.use_eos_gate = use_eos_gate
        self.memory = memory
        self.vectors = vectors
        self.automaton = automaton
        self.key_function = key_function
        self.baseline = baseline
        self.valency = Valency()

    def allowed_a(self, state, token):
        concept = state.vocabulary.concept(token)
        return (concept in (NONE, OTHER) or state.vocabulary.gate(state.r, concept) == 0
                or state.a[concept] > 0.5)

    def _gate_fraction(self, state):
        if state.predicate is None:
            return 1.0
        required = set(self.valency.entry(state.predicate)["required"])
        if not required:
            return 0.0
        return 1.0 - len(required & state.filled) / len(required)

    def _penalize_eos(self, retrieval, frac):
        # Additive -3.0*frac in log-vote space (v2.0 formula 14-5, S = log p);
        # v1.0 votes are raw exp-sums, so the equivalent is S(EOS) *= exp(-3.0*frac).
        factor = math.exp(-3.0 * frac)
        scores = list(retrieval.scores)
        prediction = list(retrieval.prediction)
        for field in (0, 3):
            if "EOS" in scores[field]:
                penalized = dict(scores[field])
                penalized["EOS"] *= factor
                scores[field] = dict(sorted(penalized.items(), key=lambda item: -item[1]))
                prediction[field] = next(iter(scores[field]))
        return Retrieval(retrieval.indices, retrieval.similarities, tuple(scores),
                         tuple(prediction), retrieval.tokens)

    def choose(self, state, retrieval, counters):
        scores = dict(retrieval.scores[0])
        valid = self.valency.valid_eos(state)
        if (retrieval.prediction[0] == "EOS" or retrieval.prediction[3] == "EOS") and not valid:
            counters["invalid_eos_attempt"] += 1
        if not valid or retrieval.prediction[3] != "EOS":
            scores.pop("EOS", None)
        if self.baseline == "C" and scores:
            filtered = {word: score for word, score in scores.items()
                        if self.allowed_a(state, retrieval.tokens[word])}
            if not filtered:
                counters["a_empty_fallback"] += 1
            else:
                scores = filtered
        word = next(iter(scores), None)
        return (word, *retrieval.prediction[1:])

    def run(self, document, mode="teacher_forcing", p_noise=0.0, seed=42, oracle_boundary=True,
            diagnostic_topk=False, top3_log=False):
        if mode not in {"teacher_forcing", "autonomous"}:
            raise ValueError("Only teacher_forcing and autonomous greedy modes are supported")
        if not 0 <= p_noise <= 1:
            raise ValueError("p_noise must be a probability")
        state = State(self.vectors, self.automaton)
        counters = {name: 0 for name in ("a_empty_fallback", "premature_eos", "missing_eos", "invalid_eos_attempt")}
        predictions, trace = [], []
        diagnostics = dict.fromkeys(("transition_calls", "h_nonzero_steps", "a_depleted_steps",
                                     "key_ablation_h_changed", "key_ablation_a_changed",
                                     "significant_events", "noise_eligible", "noise_applied",
                                     "eos_votes", "eos_valid_steps", "eos_emissions",
                                     "eos_block_no_predicate", "eos_block_missing_roles",
                                     "eos_block_state", "eos_block_length",
                                     "b_votes_valid_EOS", "b_votes_valid_BOUNDARY", "b_votes_valid_NONE"), 0)
        if self.use_eos_gate:
            diagnostics.update(dict.fromkeys(("eos_gate_penalized_steps", "eos_gate_flip_w", "eos_gate_flip_b"), 0))
        calls_before = self.automaton.transition_calls
        teacher = mode == "teacher_forcing"
        limit = len(document) + 1 if teacher else 32
        mask = np.random.default_rng(seed).random(limit) < p_noise
        ended = False
        for position in range(limit):
            local, role_vector = norm(self.vectors.P_l @ state.l.ravel()), onehot(state.r)
            h_ablated = norm(self.vectors.P_B @ np.r_[role_vector, np.zeros(32), local])
            a_ablated = norm(self.vectors.P_C @ np.r_[role_vector, state.h,
                              norm(self.vectors.W_A @ np.ones(256)), local])
            diagnostics["h_nonzero_steps"] += int(np.any(state.h))
            diagnostics["a_depleted_steps"] += int(np.any(state.a != 1))
            diagnostics["key_ablation_h_changed"] += int(np.linalg.norm(state.key("B") - h_ablated) > 1e-12)
            diagnostics["key_ablation_a_changed"] += int(np.linalg.norm(state.key("C") - a_ablated) > 1e-12)
            retrieval = self.memory.retrieve(self.key_function(state), gamma=self.gamma, use_idf=self.use_idf)
            if self.use_eos_gate:
                frac = self._gate_fraction(state)
                diagnostics["eos_gate_penalized_steps"] += int(frac > 0)
                if frac > 0:
                    before = retrieval.prediction
                    retrieval = self._penalize_eos(retrieval, frac)
                    diagnostics["eos_gate_flip_w"] += int(before[0] != retrieval.prediction[0])
                    diagnostics["eos_gate_flip_b"] += int(before[3] != retrieval.prediction[3])
            valid = self.valency.valid_eos(state)
            if valid:
                diagnostics["b_votes_valid_" + retrieval.prediction[3]] += 1
            eos_vote = retrieval.prediction[0] == "EOS" or retrieval.prediction[3] == "EOS"
            diagnostics["eos_votes"] += int(eos_vote)
            diagnostics["eos_valid_steps"] += int(valid)
            if eos_vote and not valid:
                required = set(self.valency.entry(state.predicate)["required"])
                diagnostics["eos_block_no_predicate"] += int(state.predicate is None)
                diagnostics["eos_block_missing_roles"] += int(not required.issubset(state.filled))
                diagnostics["eos_block_state"] += int(state.r not in self.valency.entry(state.predicate)["eos_states"])
                diagnostics["eos_block_length"] += int(state.length > 32)
            prediction = self.choose(state, retrieval, counters)
            predictions.append(prediction)
            word, role, concept, boundary = prediction
            ended = word == "EOS"
            diagnostics["eos_emissions"] += int(ended)
            if ended and not self.valency.gold_ready(document, position, self.vectors.vocabulary):
                counters["premature_eos"] += 1
            trace.append({"position": position, "state": state.r, "prediction": prediction,
                          "valid_eos": bool(valid), "boundary_pending": state.boundary_pending,
                          "predicate": state.predicate, "filled": sorted(state.filled),
                          "h_norm": float(np.linalg.norm(state.h)),
                          "depleted_concepts": int(np.count_nonzero(state.a == 0))})
            if diagnostic_topk:
                trace[-1]["topk_concepts"] = [int(self.memory.records[int(i)].concept) for i in retrieval.indices]
                trace[-1]["b_vote"] = retrieval.prediction[3]
            if self.use_eos_gate:
                trace[-1]["eos_gate_frac"] = frac
            if top3_log and position < 10:
                trace[-1]["top3_w"] = [[w, float(s)] for w, s in list(retrieval.scores[0].items())[:3]]
                trace[-1]["top3_b"] = [[b, float(s)] for b, s in list(retrieval.scores[3].items())[:3]]
            if ended:
                state.advance(EOS_TOKEN)
            if not teacher and (ended or word is None):
                break
            token = (document[position] if position < len(document) else EOS_TOKEN) if teacher else retrieval.tokens[word]
            if token.text == "EOS":
                break
            if concept not in (NONE, OTHER):
                diagnostics["noise_eligible"] += 1
                if mask[position]:
                    concept = OTHER
                    diagnostics["noise_applied"] += 1
            if (not oracle_boundary and boundary == "BOUNDARY" and not state.boundary_pending
                    and token.upos != "PUNCT"):
                state.reset()
            update = state.advance(token, predicted_role=role, predicted_concept=concept,
                                   boundary=token.text in HARD)
            diagnostics["significant_events"] += int(update["significant"])
            trace[-1]["next_automaton_role"] = update["automaton_role"]
        if not ended:
            counters["missing_eos"] += 1
        diagnostics["transition_calls"] = self.automaton.transition_calls - calls_before
        return {"predictions": predictions, "counters": counters, "steps": len(predictions),
                "diagnostics": diagnostics,
                "a_empty_fallback_rate": counters["a_empty_fallback"] / max(1, len(predictions)),
                "a_empty_fallback_limit_ok": counters["a_empty_fallback"] <= 0.05 * len(predictions),
                "trace": trace, "gold": gold_fields(document, self.vectors.vocabulary)}
