from __future__ import annotations

from collections import Counter
import math

import numpy as np

from .config import ACTIONS, CONTENT_ROLES, HARD, NONE, OTHER, ROLES
from .data import gold_fields
from .learning import gold_actions
from .state import BOUNDARY_WORDS, EOS_TOKEN, STOP, State, Token


def _gold_readiness(document, valency):
    actions = gold_actions(document)
    frames, filled, predicate, pending, ready = [], set(), None, False, []
    for position, token in enumerate([*document, EOS_TOKEN]):
        ready.append(predicate is not None and set(valency.entry(predicate)["required"]) <= filled)
        if token.text == "EOS":
            break
        if pending:
            filled, predicate, pending = set(), None, False
        if actions[position] == "PUSH":
            frames.append((filled, predicate))
            filled, predicate = set(), None
        elif actions[position] == "POP" and frames:
            filled, predicate = frames.pop()
        if token.role in CONTENT_ROLES and token.upos != "PUNCT":
            filled.add(token.role)
        if token.upos == "VERB":
            predicate = token.lemma
        pending = token.text in HARD and not frames
    return ready


class Decoder:
    def __init__(self, memory, vectors, automaton, config, key_function=None, pointer_only=False,
                 force_exact=False, retrieval_only=False):
        self.memory, self.vectors, self.automaton, self.config = memory, vectors, automaton, config
        self.key_function = key_function or (lambda state: state.key())
        self.pointer_only = pointer_only
        self.force_exact = force_exact
        self.retrieval_only = retrieval_only

    def scores(self, state, retrieval, joint_predictions=None, joint_head_predictions=None):
        cfg = self.config
        probabilities = retrieval.p_s if self.pointer_only and retrieval.route == "pointer" else retrieval.probabilities
        base = {word: math.log(p) for word, p in probabilities[0].items() if p > 0}
        if not base:
            return {}, {"empty_support": 1}
        diagnostics = {"a_empty_fallback": 0, "loop_guard_hit": 0}
        top = sorted(base, key=lambda word: -base[word])[:cfg.fallback_width]
        residual = {}
        for word in base:
            token = retrieval.tokens[word]
            c = self.vectors.vocabulary.concept(token)
            residual[word] = float(state.a[c]) if c not in (NONE, OTHER) and token.upos != "PUNCT" else 1.0
        fallback = bool(top) and all(residual[w] < cfg.theta_a for w in top)
        diagnostics["a_empty_fallback"] = int(fallback and cfg.depletion != "none")
        auto = {}
        if cfg.lambda_m:
            for word in base:
                joint = (joint_predictions or {}).get(word)
                if joint is None:
                    joint = self.memory.joint_field_prediction(retrieval, word)
                head = (joint_head_predictions or {}).get(word)
                if joint is None or head is None:
                    auto[word] = 0.0
                else:
                    auto[word] = float(head["score"])
            normalizer = sum(auto.values())
            auto = {w: math.log(max(p / max(normalizer, 1e-300), 1e-300)) for w, p in auto.items()}
        coverage = state.valency.coverage(state)
        entry = state.valency.entry(state.predicate)
        scored = {}
        for word, logp in base.items():
            token = retrieval.tokens[word]
            c = self.vectors.vocabulary.concept(token)
            score = logp
            if cfg.lambda_m:
                score += cfg.lambda_m * (auto[word] - logp)
            content = c not in (NONE, OTHER) and token.upos != "PUNCT" and word not in {"EOS", "BOUNDARY"}
            if content and not fallback:
                if cfg.depletion == "soft":
                    score += cfg.beta_a * (residual[word] - cfg.theta_a)
                elif cfg.depletion == "hard" and residual[word] < cfg.theta_a:
                    score = -math.inf
            if word == "EOS":
                if state.p:
                    score = -math.inf
                elif cfg.eos == "soft":
                    boundary_override = bool(state.boundary_pending and state.p == 0)
                    if boundary_override:
                        diagnostics["boundary_eos_override"] = int(coverage < 1.0)
                    else:
                        score += cfg.beta_eos * (coverage - 1)
                    score -= cfg.beta_state * int(state.r not in entry["eos_states"])
                    score += cfg.beta_len * int(state.length > cfg.l_max)
                elif cfg.eos == "hard" and not state.valency.valid(state):
                    score = -math.inf
            scored[word] = float(score)
        winner = max(base, key=base.get)
        if (cfg.depletion != "none" and winner == getattr(state, "last_word", None)
                and residual[winner] < cfg.theta_a and state.length > cfg.l_max / 2):
            diagnostics["loop_guard_hit"] = 1
            if state.p == 0:
                scored["BOUNDARY_CANDIDATE"] = max(base.values()) + cfg.beta_len
        if (cfg.eos != "none" and state.length >= cfg.l_max and state.p == 0
                and not state.boundary_pending):
            scored["BOUNDARY_CANDIDATE"] = max(base.values()) + cfg.beta_len
            diagnostics["length_guard_hit"] = 1
        return dict(sorted(scored.items(), key=lambda item: -item[1])), diagnostics

    def step(self, state, previous_node=None):
        # A consumed top-level boundary resets context before the next query.
        # Do this before key construction, not later while consuming its result.
        state.prepare_next()
        retrieval = self.memory.retrieve(self.key_function(state), previous_node=previous_node,
                                         force_exact=self.force_exact)
        probabilities = retrieval.p_s if self.pointer_only and retrieval.route == "pointer" else retrieval.probabilities
        prediction = tuple(max(field, key=field.get) for field in probabilities)
        joint_predictions = {word: self.memory.joint_field_prediction(retrieval, word)
                             for word in probabilities[0]}
        pair_probabilities = self.automaton.joint_probabilities_for_tokens(
            state, [(word, retrieval.tokens[word]) for word in probabilities[0]])
        joint_head_predictions = {}
        for word, joint in joint_predictions.items():
            if joint is None:
                continue
            role = joint["fields"][0]
            row = pair_probabilities[word][ROLES.index(role)]
            action_index = int(row.argmax())
            joint_score = float(row[action_index]) * float(joint["probability"])
            joint_head_predictions[word] = {
                "role": role, "action": ACTIONS[action_index],
                "score": joint_score,
                "role_action_probability": float(row[action_index]),
                "retrieved_tuple_probability": float(joint["probability"]),
                "probabilities": {action: float(row[i]) for i, action in enumerate(ACTIONS)}}
        scores, diagnostics = self.scores(state, retrieval, joint_predictions, joint_head_predictions)
        coverage = state.valency.coverage(state)
        memory_eos = prediction[0] == "EOS" or prediction[3] == "EOS"
        diagnostics.update({"eos_votes": int(memory_eos),
                            "marginal_eos_votes": int(memory_eos),
                            "soft_eos_gap_sum": coverage - 1 if memory_eos else 0.0,
                            "pointer_steps": int(retrieval.route == "pointer"),
                            "global_steps": int(retrieval.route == "global"),
                            "no_predicate": int(state.predicate is None),
                            "fallback_valency_steps": int(state.predicate not in state.valency.predicates)
                            if hasattr(state.valency, "predicates") else 0})
        ordered = [w for w in scores if math.isfinite(scores[w])]
        joint_rejections = 0
        invalid_eos_attempt = 0
        selected, selected_joint = None, None
        for candidate in ordered:
            if candidate == "BOUNDARY_CANDIDATE":
                selected = candidate
                break
            joint = joint_predictions.get(candidate)
            if joint is None:
                joint_rejections += 1
                continue
            if candidate == "EOS" and cfg_eos_invalid(state, joint["fields"][2], self.config):
                invalid_eos_attempt = 1
                continue
            selected, selected_joint = candidate, joint
            break
        diagnostics.update({"joint_support_rejections": joint_rejections,
                            "joint_support_size": len({self.memory.records[int(i)].token.text
                                                        for i in retrieval.indices}),
                            "invalid_eos_attempt": invalid_eos_attempt,
                            "joint_field_probability": (0.0 if selected_joint is None
                                                        else selected_joint["probability"]),
                            "joint_field_support": (0 if selected_joint is None
                                                    else selected_joint["support"]),
                            "boundary_eos_override_used": int(
                                self.config.eos == "soft" and state.boundary_pending
                                and state.p == 0 and selected == "EOS")})
        if selected is None:
            return None, None, {"scores": scores, "diagnostics": diagnostics, "retrieval": retrieval,
                                "coverage": coverage}
        word = selected
        if word == "BOUNDARY_CANDIDATE":
            token = Token("BOUNDARY_CANDIDATE", "BOUNDARY_CANDIDATE", "PUNCT", role="BOUNDARY")
            chosen = (word, "BOUNDARY", NONE, "BOUNDARY")
        else:
            token = retrieval.tokens[word]
            chosen = (word, *selected_joint["fields"])
        selected_head = joint_head_predictions.get(word)
        return chosen, token, {"scores": scores, "diagnostics": diagnostics,
                               "retrieval": retrieval, "coverage": coverage,
                               "predicted_action": (None if selected_head is None else selected_head["action"]),
                               "predicted_state_role": (None if selected_joint is None
                                                        else selected_joint["fields"][0]),
                               "joint_head_action_probabilities": (None if selected_head is None
                                                                   else selected_head["probabilities"])}

    def run(self, document=None, mode="teacher_forcing", oracle_concept=False,
            oracle_boundary=True, p_noise=0.0, seed=None, state=None, max_steps=None, trace=True,
            seed_prefix=()):
        if mode not in {"teacher_forcing", "autonomous"} or not 0 <= p_noise <= 1:
            raise ValueError("Expected teacher_forcing/autonomous and probability noise")
        teacher = mode == "teacher_forcing"
        if document is None and teacher:
            raise ValueError("Teacher forcing requires a document")
        seed_prefix = tuple(seed_prefix)
        if seed_prefix and teacher:
            raise ValueError("seed_prefix is only valid in autonomous mode")
        if any(not isinstance(token, Token) or token.text == "EOS" for token in seed_prefix):
            raise ValueError("seed_prefix must contain non-EOS Token instances")
        has_gold = document is not None
        document = [] if document is None else list(document)
        state = state or State(self.vectors, self.automaton, self.config, self.retrieval_only)
        budget = self.config.max_steps if max_steps is None else max_steps
        if type(budget) is not int or budget < 1:
            raise ValueError("max_steps must be positive")
        limit = len(document) + 1 if teacher else budget
        rng = np.random.default_rng(self.config.seed if seed is None else seed)
        predictions, traces, counters, diagnostics = [], [], Counter(), Counter()
        previous_node, termination = None, "budget"
        expected_rows = gold_fields(document, self.vectors.vocabulary)
        gold_ready = _gold_readiness(document, state.valency) if has_gold else []
        previous_prediction = ""
        length_reported = False
        before = Counter(state.counters)
        before_automaton = Counter(self.automaton.counters)
        seed_traces = []
        for seed_position, token in enumerate(seed_prefix):
            before_seed = (state.r, state.p, state.predicate, state.length)
            is_boundary = (token.text in HARD or token.text in BOUNDARY_WORDS or
                           (token.text == "," and previous_prediction in STOP))
            update = state.advance(token, boundary=is_boundary)
            state.last_word = token.text
            seed_traces.append({"position": seed_position, "token": token.text,
                "state": before_seed[0], "depth": before_seed[1],
                "predicate": before_seed[2], "length": before_seed[3],
                "role": update.get("event_role", update.get("role")),
                "action": update.get("action"), "next_state": state.r,
                "next_depth": state.p, "boundary": is_boundary})
            previous_prediction = token.lemma.lower()
            if is_boundary and state.p == 0:
                previous_node = None
        position_offset = len(seed_prefix)
        for step_index in range(limit):
            position = position_offset + step_index
            if state.length < self.config.l_max or state.boundary_pending:
                length_reported = False
            before_state = (state.r, state.p, state.predicate, state.length)
            diagnostics[f"stack_depth_{state.p}_steps"] += 1
            chosen, generated, info = self.step(state, previous_node)
            diagnostics.update(info["diagnostics"])
            for name in ("a_empty_fallback", "loop_guard_hit", "invalid_eos_attempt"):
                counters[name] += info["diagnostics"].get(name, 0)
            retrieval = info["retrieval"]
            previous_node = retrieval.node
            if chosen is None:
                termination = "no_candidates"
                break
            predictions.append(chosen)
            if retrieval.route == "pointer" and position < len(document) + 1:
                expected = expected_rows[position]
                for field, name in enumerate(("w", "r", "c", "b")):
                    diagnostics[f"pointer_correct_{name}"] += int(chosen[field] == expected[field])
            if trace:
                traces.append({"position": position, "state": before_state[0], "depth": before_state[1],
                               "predicate": before_state[2], "length": before_state[3],
                               "V_soft": info["coverage"], "prediction": list(chosen),
                               "transition_role_proposal": info.get("predicted_state_role"),
                               "action_proposal": info.get("predicted_action"),
                               "joint_head_action_probabilities": info.get(
                                   "joint_head_action_probabilities"),
                               "unbinding_norms": {role: float(np.linalg.norm(state.unbind(role)))
                                                   for role in CONTENT_ROLES},
                               "route": retrieval.route, "entropy": retrieval.entropy,
                               "agreement": retrieval.agreement,
                               "top3": [[w, s] for w, s in list(info["scores"].items())[:3] if math.isfinite(s)]})
            if chosen[0] == "EOS":
                counters["early_eos"] += int(has_gold and position < len(document))
                counters["premature_eos"] += int(position < len(gold_ready)
                                                and info["coverage"] >= self.config.theta_v
                                                and not gold_ready[position])
                if not teacher:
                    state.advance(EOS_TOKEN)
                    termination = "eos"
                    break
            consumed = (document[position] if position < len(document) else EOS_TOKEN) if teacher else generated
            if consumed.text == "EOS":
                termination = "eos" if chosen[0] == "EOS" else "teacher_end_without_eos"
                break
            used_concept = (NONE if self.retrieval_only else
                            self.vectors.vocabulary.concept(consumed) if oracle_concept else chosen[2])
            if used_concept not in (NONE, OTHER):
                diagnostics["noise_eligible"] += 1
                if rng.random() < p_noise:
                    used_concept = OTHER
                    diagnostics["noise_applied"] += 1
            gold_boundary = has_gold and position < len(document) and document[position].text in HARD
            predicted_boundary = (chosen[3] == "BOUNDARY"
                                  or generated.text in HARD or generated.text in BOUNDARY_WORDS
                                  or (generated.text == "," and previous_prediction in STOP))
            previous_prediction = generated.lemma.lower()
            is_boundary = ((consumed.text in HARD or consumed.text in BOUNDARY_WORDS) if self.retrieval_only
                           else gold_boundary if oracle_boundary and has_gold else predicted_boundary)
            diagnostics["gold_boundaries"] += int(gold_boundary)
            diagnostics["predicted_boundaries"] += int(predicted_boundary)
            diagnostics["applied_boundaries"] += int(is_boundary)
            transition_kwargs = {}
            if not teacher:
                transition_kwargs = {"forced_action": info.get("predicted_action"),
                    "predicted_state_role": info.get("predicted_state_role")}
            update = state.advance(consumed, predicted_role=chosen[1], predicted_concept=used_concept,
                                   boundary=is_boundary, **transition_kwargs)
            state.last_word = consumed.text
            if state.length >= self.config.l_max and not length_reported:
                counters["missing_eos"] += 1
                length_reported = True
            if trace:
                traces[-1]["action"] = update.get("action", state.last_action)
                traces[-1]["next_state"] = state.r
                traces[-1]["next_depth"] = state.p
                traces[-1]["h_norm"] = float(np.linalg.norm(state.h))
                traces[-1]["B_norm"] = float(np.linalg.norm(state.B))
            if is_boundary and state.p == 0:
                previous_node = None
        counters.update({k: v - before[k] for k, v in state.counters.items() if v != before[k]})
        counters.update({k: v - before_automaton[k] for k, v in self.automaton.counters.items()
                         if v != before_automaton[k]})
        counters["documents_without_eos"] += int(termination != "eos")
        counters["budget_exhausted"] += int(termination == "budget")
        votes = diagnostics["eos_votes"]
        diagnostics["soft_eos_gap"] = diagnostics["soft_eos_gap_sum"] / votes if votes else 0.0
        return {"predictions": predictions, "trace": traces, "counters": dict(counters),
                "diagnostics": dict(diagnostics), "termination": termination,
                "steps": len(predictions), "budget": budget,
                "gold": gold_fields(document, self.vectors.vocabulary),
                "seed_trace": seed_traces}


def cfg_eos_invalid(state, boundary_vote, config):
    if state.p > 0:
        return True
    if config.eos == "none":
        return False
    if boundary_vote != "EOS" or state.predicate is None:
        if config.eos == "hard":
            return True
        if not (config.eos == "soft" and state.boundary_pending and boundary_vote == "EOS"):
            return True
    if config.eos == "hard":
        return not state.valency.valid(state)
    if config.eos == "soft" and state.boundary_pending:
        return False
    return state.valency.coverage(state) < config.theta_v
