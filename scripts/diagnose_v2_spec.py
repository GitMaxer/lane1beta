"""Read-only checkpoint diagnostics; run through tools/limited_run.py."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import copy
from dataclasses import asdict, replace
import json
import hashlib
import math
from pathlib import Path, PureWindowsPath
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from scripts.run_v2_spec import in_capped_job
from ziwago.v2_spec.config import ACTIONS, CONTENT_ROLES, HARD, NONE, ROLES
from ziwago.v2_spec.data import CACHE, digest, gold_fields, load_cached_corpus
from ziwago.v2_spec.decoder import Decoder, cfg_eos_invalid
from ziwago.v2_spec.memory import Memory, _normalize, _readonly
from ziwago.v2_spec.model import FrontierModel
from ziwago.v2_spec.state import EOS_TOKEN, STOP, State, Token, input_class, norm


def cosine(left, right):
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.clip(left @ right / denominator, -1, 1)) if denominator else None


def distribution(values):
    values = [float(v) for v in values if v is not None]
    if not values:
        return {"n": 0}
    if not np.isfinite(values).all():
        raise ValueError("Non-finite diagnostic measurement")
    return {"n": len(values), "min": min(values), "p10": float(np.quantile(values, .1)),
            "median": float(np.median(values)), "mean": float(np.mean(values)),
            "p90": float(np.quantile(values, .9)), "max": max(values)}


def entropy(probabilities):
    return -math.fsum(float(p) * math.log(float(p)) for p in probabilities if p > 0)


def winner(scores, state, boundary, config):
    ordered = [word for word, value in scores.items() if math.isfinite(value)]
    if ordered and ordered[0] == "EOS" and cfg_eos_invalid(state, boundary, config):
        ordered.remove("EOS")
    return ordered[0] if ordered else None


def head_metrics(automaton, state, token, gold_role=None):
    pi, chi = automaton.probabilities(state, token)
    target, _ = automaton.manual_successor(state.r, token)
    return {"pi_max": float(pi.max()), "pi_entropy": entropy(pi),
            "pi_argmax": ROLES[int(pi.argmax())], "manual_target": target,
            "pi_manual_target": float(pi[ROLES.index(target)]),
            "pi_gold_role": float(pi[ROLES.index(gold_role)]) if gold_role is not None else None,
            "chi_max": float(chi.max()), "chi_entropy": entropy(chi),
            "chi_argmax": ACTIONS[int(chi.argmax())], "input_class": input_class(token)}


class ObservedState(State):
    def __init__(self, model):
        super().__init__(model.vectors, model.automaton, model.config)
        self.measurements = []

    def _apply_action(self, role, action):
        self._head = head_metrics(self.automaton, self, self._token)
        self._recurrence_h = self.h.copy()
        old_role = self.r
        super()._apply_action(role, action)
        self._gate_role = self.r if action == "POP" else old_role
        self._frame_B = self.B.copy()

    def advance(self, token, **kwargs):
        self._token = token
        old_h, old_B, old_key = self.h.copy(), self.B.copy(), self.key()
        resets = self.counters["boundary_reset"]
        update = super().advance(token, **kwargs)
        if token.text == "EOS":
            return update
        concept = kwargs.get("predicted_concept")
        concept = self.vocabulary.concept(token) if concept is None else concept
        decay = self.vectors.lambdas
        innovation = (1 - decay) * self.vectors.input(token, concept)
        carry = decay * np.roll(self._recurrence_h, -1)
        raw = carry + innovation
        np.testing.assert_allclose(self.h, norm(raw), atol=1e-14)
        reset = self.counters["boundary_reset"] != resets
        event = "reset" if reset else update["action"] if update["action"] in {"PUSH", "POP"} else (
            "significant" if update["significant"] else "no_event")
        self.measurements.append({
            "word": token.text, "event": event, "action": update["action"],
            "significant": update["significant"], "concept": int(concept),
            "lexical_concept": self.vocabulary.concept(token), "event_role": update["event_role"],
            "h_norm": float(np.linalg.norm(self.h)), "B_norm": float(np.linalg.norm(self.B)),
            "h_cos_previous": cosine(self.h, old_h), "B_cos_previous": cosine(self.B, old_B),
            "B_cos_frame_before_event": cosine(self.B, self._frame_B),
            "h_raw_norm": float(np.linalg.norm(raw)), "innovation_norm": float(np.linalg.norm(innovation)),
            "carry_norm": float(np.linalg.norm(carry)), "key_cos_previous": cosine(self.key(), old_key),
            "debit": update["depletion_amount"], "head": self._head,
            "significant_blockers": [name for name, failed in (
                ("special_concept", concept >= 256),
                ("noncontent_event_role", update["event_role"] not in CONTENT_ROLES),
                ("lexical_gate", token.lemma.lower() in STOP or token.upos == "PUNCT"),
                ("state_concept_gate", not self.vocabulary.gate(self._gate_role, concept))) if failed],
            "unbind_current_filler_cos": cosine(self.unbind(update["event_role"]),
                self.vectors.input(token, concept)) if update["significant"] else None,
        })
        return update


class ConsumedWordState(ObservedState):
    def advance(self, token, **kwargs):
        if token.text == "EOS":
            return super().advance(EOS_TOKEN, **kwargs)
        known = token.text in self.vocabulary.tokens
        lexical = self.vocabulary.tokens[token.text] if known else Token(token.text, token.text.lower(), "X")
        kwargs.update(predicted_role=None, predicted_concept=self.vocabulary.concept(lexical))
        update = super().advance(lexical, **kwargs)
        self.measurements[-1]["input_metadata"] = {
            "policy": "consumed_word", "lexical_source": "bank_lexicon" if known else "surface_only_OOV",
            "event_role_source": "frozen_automaton", "ignored_selected_fields": True}
        return update


class RekeyedMemory(Memory):
    def __init__(self, bank, keys):
        normalized = _normalize(keys, matrix=True)
        if normalized.shape != bank.keys.shape:
            raise ValueError("Rekeying requires one key per frozen record")
        self.config, self.records = bank.config, bank.records
        self.vocabulary, self._field_ranks, self.tokens = bank.vocabulary, bank._field_ranks, bank.tokens
        unchanged = np.array_equal(keys, bank.keys)
        self.keys = _readonly(bank.keys if unchanged else normalized)
        self.E = replace(bank.E, keys=self.keys)
        if unchanged:
            self.S = bank.S
        else:
            sums = np.zeros_like(bank.S.prototypes)
            np.add.at(sums, bank.S.record_nodes, self.keys)
            prototypes = _readonly(_normalize(sums, matrix=True))
            nodes = tuple(replace(node, prototype=prototypes[i]) for i, node in enumerate(bank.nodes))
            self.S = replace(bank.S, prototypes=prototypes, nodes=nodes)
        self._origin_fingerprint = bank.fingerprint()
        self._validation = self._unvalidated()
        self._validation["reason"] = "rekeyed_exact_only_view"
        self._telemetry = Counter()
        self._last_index_search = None

    @property
    def effective_backend(self):
        return "exact"

    def retrieve(self, key, previous_node=None, use_semantic=None, force_exact=True):
        if force_exact is not True:
            raise ValueError("Rekeyed memory requires explicit exact search")
        return super().retrieve(key, previous_node, use_semantic, force_exact=True)

    def index_neighbors(self, key, k=None):
        raise ValueError("Rekeyed memory has no valid ANN index")

    def validate_index(self, validation_keys):
        raise ValueError("Rekeyed memory has no valid ANN index")

    def state_dict(self):
        raise ValueError("Rekeyed memory is an unsavable diagnostic view")

    def fingerprint(self):
        checksum = hashlib.sha256(self._origin_fingerprint.encode())
        for name, value in (("keys", self.keys), ("prototypes", self.S.prototypes)):
            checksum.update(json.dumps([name, value.dtype.str, list(value.shape)]).encode())
            checksum.update(value.tobytes(order="C"))
        return checksum.hexdigest()

    @property
    def report(self):
        return {"kind": "rekeyed_exact_only", "origin_fingerprint": self._origin_fingerprint,
                "fingerprint": self.fingerprint(), "records": len(self.records), "nodes": len(self.nodes),
                "topology": "fixed_original_topology", "record_metadata": "original annotations, not causal replay states",
                "index_valid_for_reindexed_keys": False, "effective_backend": "exact",
                "prototype_reduction": "normalized E keys summed in original record order within original membership, then normalized",
                "no_op": "bit-identical original keys reuse original prototypes",
                "telemetry": dict(self._telemetry)}


def consumed_word_bank_keys(model, documents):
    keys = []
    for document in documents:
        state = ConsumedWordState(model)
        for token in (*document, EOS_TOKEN):
            keys.append(state.key())
            if token.text != "EOS":
                state.advance(Token(token.text, token.text.lower(), "X"), boundary=token.text in HARD)
                state.last_word = token.text
    return _readonly(keys)


def causal_key_model(model):
    expected = [(doc_id, position, token.text) for doc_id, document in enumerate(model.training_documents)
                for position, token in enumerate((*document, EOS_TOKEN))]
    observed = [(record.document, record.position, record.token.text) for record in model.memory.records]
    if expected != observed or any(token.text == "EOS" for doc in model.training_documents for token in doc):
        raise ValueError("Causal rekeying requires unchanged ordered train documents and one terminal EOS")
    candidate = copy(model)
    candidate.memory = RekeyedMemory(model.memory, consumed_word_bank_keys(model, model.training_documents))
    return candidate


def key_geometry_probe(original, rekeyed, rows):
    comparisons = []
    for row in rows:
        key = row["word_readout"]["features"][-original.config.d_z:]
        sample = {"document": row["document"], "position": row["position"], "gold": row["gold"]}
        for name, bank in (("original", original), ("causal", rekeyed)):
            retrieval = bank.retrieve(key, use_semantic=False, force_exact=True)
            sample[name] = {"indices": retrieval.indices.tolist(), "prediction": retrieval.prediction[0],
                            "gold_mass": retrieval.p_e[0].get(row["gold"], 0.),
                            "nearest_cosine": float(retrieval.similarities[0])}
        comparisons.append(sample)
    summary = {}
    for name in ("original", "causal"):
        summary[name] = {}
        for group, eos in (("all", None), ("non_EOS", False), ("EOS", True)):
            subset = [row for row in comparisons if eos is None or (row["gold"] == "EOS") == eos]
            summary[name][group] = {"positions": len(subset),
                "supported": sum(row[name]["gold_mass"] > 0 for row in subset),
                "correct": sum(row[name]["prediction"] == row["gold"] for row in subset)}
    return {"scope": "paired pure E retrieval on identical causal queries; no S, surface-context mixture or scorer",
            "rows": comparisons, "summary": summary}


def score_variants(model, config=None):
    cfg = model.config if config is None else config
    return {name: Decoder(model.memory, model.vectors, model.automaton, config, force_exact=True)
            for name, config in {
                "full": cfg,
                "no_auto": replace(cfg, lambda_m=0.0),
                "no_depletion": replace(cfg, depletion="none"),
                "no_auto_no_depletion": replace(cfg, lambda_m=0.0, depletion="none"),
                "no_eos_penalties": replace(cfg, beta_eos=0.0, beta_state=0.0),
                "no_eos_control": replace(cfg, eos="none"),
                "no_depletion_no_eos_control": replace(cfg, depletion="none", eos="none"),
            }.items()}


def query_controls(state, memory, gold):
    vectors = state.vectors
    structural = np.concatenate((np.eye(len(ROLES))[ROLES.index(state.r)], state._stack_features()))
    local = norm(vectors.P_l @ state.l.ravel())
    pool = norm(vectors.P_h @ (state.h + state.B))
    pieces = (vectors.P[:, :18] @ structural, vectors.P[:, 18:82] @ local,
              vectors.P[:, 82:] @ pool)
    queries = {
        "full": state.key(),
        "no_HRR": norm(vectors.P @ np.concatenate((structural, local, norm(vectors.P_h @ state.h)))),
        "no_SSM": norm(vectors.P @ np.concatenate((structural, local, norm(vectors.P_h @ state.B)))),
        "no_local": norm(pieces[0] + pieces[2]),
        "no_structure": norm(pieces[1] + pieces[2]),
    }
    result = {"projected_component_norms": {name: float(np.linalg.norm(piece))
              for name, piece in zip(("structure", "local", "pool"), pieces)}}
    for name, query in queries.items():
        if not np.linalg.norm(query):
            result[name] = {"zero_query": True}
            continue
        ids, sims = memory.exact_neighbors(query)
        probabilities = memory._episode(ids, sims)[0]
        result[name] = {"cos_full": cosine(query, queries["full"]),
                        "gold_in_topk": any(memory.records[int(i)].token.text == gold for i in ids),
                        "gold_mass": probabilities.get(gold, 0.0),
                        "winner": max(probabilities, key=probabilities.get)}
    return result


def top_concepts(probabilities, vocabulary):
    return [{"id": int(concept), "label": vocabulary.concepts[concept], "probability": float(probability)}
            for concept, probability in sorted(probabilities.items(), key=lambda item: -item[1])[:3]]


class PointerMemory:
    def __init__(self, bank, bonus):
        if isinstance(bonus, bool) or not isinstance(bonus, (int, float)) or not math.isfinite(bonus) or bonus < 0:
            raise ValueError("pointer_bonus must be finite and nonnegative")
        self.bank, self.bonus = bank, float(bonus)
        self.source = self.target = None

    def __getattr__(self, name):
        return getattr(self.bank, name)

    def successor(self, source):
        if source is None or source + 1 >= len(self.records):
            return None
        current, following = self.records[source:source + 2]
        if (current.token.text == "EOS" or current.boundary == "EOS"
                or current.document != following.document or following.position != current.position + 1):
            return None
        return source + 1

    def reference(self, index):
        if index is None:
            return None
        record = self.records[index]
        return {"index": int(index), "document": record.document, "position": record.position, "word": record.token.text}

    def exact_neighbors(self, key, k=None):
        query, k = _normalize(key), self.bank._k(k)
        self.cosines = np.clip(self.keys @ query, -1.0, 1.0)
        self.global_order = np.lexsort((np.arange(len(self.records)), -self.cosines))
        self.ranks = np.empty(len(self.records), dtype=np.int64)
        self.ranks[self.global_order] = np.arange(1, len(self.records) + 1)
        self.target = self.successor(self.source)
        scores = self.cosines.copy()
        if self.target is not None:
            scores[self.target] += self.bonus
        ids = np.lexsort((np.arange(len(self.records)), -scores))[:k]
        self.query = {
            "previous_source": self.reference(self.source), "successor": self.reference(self.target),
            "successor_global_rank": int(self.ranks[self.target]) if self.target is not None else None,
            "successor_in_global_topk": bool(self.ranks[self.target] <= k) if self.target is not None else None,
            "successor_in_selected_topk": bool(self.target in ids) if self.target is not None else None,
            "successor_cosine": float(self.cosines[self.target]) if self.target is not None else None,
            "successor_effective_score": float(scores[self.target]) if self.target is not None else None,
            "bonus_applied": self.bonus if self.target is not None else 0.0,
            "global_topk": self.global_order[:k].tolist(), "selected_topk": ids.tolist(),
        }
        self._telemetry["exact_queries"] += 1
        return _readonly(ids), _readonly(self.cosines[ids])

    def _episode(self, ids, similarities):
        scores = similarities + np.where(ids == self.target, self.bonus, 0.0)
        return self.bank._episode(ids, scores)

    def retrieve(self, key, previous_node=None, use_semantic=None, force_exact=True):
        if not force_exact:
            raise ValueError("Pointer diagnostic requires exact search")
        return Memory.retrieve(self, key, previous_node, use_semantic, force_exact=True)

    def select_source(self, word, retrieval):
        self.source = next((int(index) for index in retrieval.indices
                            if self.records[int(index)].token.text == word), None)
        return self.reference(self.source)


def state_payload(state):
    return {**state.snapshot(), "surface_words": state.surface_words,
            "last_word": getattr(state, "last_word", None),
            "vectors": {name: getattr(state, name).tolist() for name in ("h", "B", "S", "l", "a")},
            "frames": [{**frame, "B": frame["B"].tolist(), "filled": sorted(frame["filled"])}
                       for frame in state._frames]}


def causal_state_digest(state):
    return hashlib.sha256(json.dumps(state_payload(state), sort_keys=True, allow_nan=False).encode()).hexdigest()


def recurrent_state_digest(state, history, previous_node):
    payload = state_payload(state)
    for name in ("absolute_pos", "counters"):
        payload.pop(name)
    payload.update(context_history=history, previous_node=previous_node)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _validate_metadata_policy(policy, pointer_bonus):
    if not isinstance(policy, str) or policy not in {"independent", "shadow", "joint"}:
        raise ValueError("metadata_policy must be independent, shadow or joint")
    if policy != "independent" and pointer_bonus is not None:
        raise ValueError("Joint metadata diagnostics do not support pointer_bonus (including zero)")


def empirical_joint_metadata(memory, retrieval, chosen, *, key=None, previous_node=None):
    """Semantic smoothing mass has no empirical joint label and stays unattributed."""
    context = memory if isinstance(memory, ContextMemory) else None
    bank = context.bank if context is not None else memory
    if isinstance(bank, PointerMemory):
        raise ValueError("Joint metadata diagnostics do not support pointer_bonus (including zero)")

    def fields(values):
        return {"role": str(values[0]), "concept": int(values[1]), "boundary": str(values[2])}

    word = chosen[0] if chosen is not None else None
    baseline = fields(chosen[1:]) if chosen is not None else None
    alpha = float(context.query["weight"]) if context is not None else 0.0
    lam = float(bank.config.lambda_r) if retrieval.route == "pointer" else 0.0
    scales = {"episodic": (1 - alpha) * (1 - lam), "context": alpha,
              "semantic": (1 - alpha) * lam}
    report = {"word": word, "baseline": baseline, "proposed": baseline,
              "empirical_support": 0, "joint_support": 0, "empirical_mass": 0.0,
              "baseline_joint_mass": 0.0, "proposed_joint_mass": 0.0,
              "proposed_conditional_probability": None,
              "selected_word_mass": float(retrieval.probabilities[0].get(word, 0.0)),
              "smoothing_only_unattributed_mass": 0.0, "mass_accounting_error": 0.0,
              "semantic_word_normalizer": None, "base_word_normalizer": 1.0,
              "sources": {name: {"weight": weight, "support": 0, "mass": 0.0}
                          for name, weight in scales.items()},
              "contributing_records": [], "proposal_changed": False, "fallback_reason": None}
    if chosen is None:
        report["fallback_reason"] = "no_selection"
        return report

    contributions = defaultdict(dict)

    def add(index, source, mass):
        index, mass = int(index), float(mass)
        if mass > 0 and bank.records[index].token.text == word:
            values = contributions[index]
            values[source] = values.get(source, 0.0) + mass

    def occurrences(ids, similarities, scale, source):
        if not scale or not len(ids):
            return
        weights = np.exp(bank.config.gamma * (similarities - np.max(similarities)))
        total = math.fsum(float(weight) for weight in weights)
        for index, weight in zip(ids, weights):
            add(index, source, scale * float(weight) / total)

    base_normalizer = 1.0
    if retrieval.route == "pointer":
        if previous_node is None or not bank.graph[previous_node] or retrieval.p_s is None:
            raise ValueError("Pointer metadata requires previous-node outgoing support and p_s")
        # Match the final E/S word normalization; context mixing occurs after it.
        base_normalizer = math.fsum((1 - lam) * retrieval.p_e[0].get(w, 0.0) +
                                    lam * retrieval.p_s[0].get(w, 0.0) for w in bank.vocabulary[0])
        report["base_word_normalizer"] = float(base_normalizer)
    occurrences(retrieval.indices, retrieval.similarities,
                scales["episodic"] / base_normalizer, "episodic")
    if alpha:
        ids = context.query["candidate_ids"]
        if context.policy in {"cosine", "bigram"}:
            if key is None:
                raise ValueError("Cosine context metadata requires the retrieval key")
            similarities = np.clip(bank.keys[ids] @ _normalize(key), -1, 1)
        else:
            similarities = np.zeros(len(ids))
        occurrences(ids, similarities, alpha, "context")

    if scales["semantic"]:
        outgoing = bank.graph[previous_node]
        total_edges = sum(outgoing.values())
        vocabulary, laplace = bank.vocabulary[0], bank.config.laplace
        raw_words = dict.fromkeys(vocabulary, 0.0)
        per_member = {}
        for node_id, count in outgoing.items():
            node = bank.S.nodes[node_id]
            probability = count / total_edges
            denominator = node.count + laplace * len(vocabulary)
            per_member[node_id] = probability / denominator
            # Same accumulation order as node_probabilities -> _probabilities.
            for value in vocabulary:
                raw_words[value] += probability * ((node.field_counts[0].get(value, 0) + laplace) / denominator)
        normalizer = math.fsum(raw_words.values())
        report["semantic_word_normalizer"] = float(normalizer)
        scale = scales["semantic"] / (base_normalizer * normalizer)
        for index, node_id in enumerate(bank.S.record_nodes):
            if int(node_id) in per_member:
                add(index, "semantic", scale * per_member[int(node_id)])
        if word in raw_words:
            report["smoothing_only_unattributed_mass"] = float(
                scale * math.fsum(weight * laplace for weight in per_member.values()))

    joints = defaultdict(list)
    first = {}
    for index, sources in sorted(contributions.items()):
        record = bank.records[index]
        joint = (record.role, int(record.concept), record.boundary)
        mass = math.fsum(sources.values())
        joints[joint].append(mass)
        first.setdefault(joint, index)
        report["contributing_records"].append(
            {"index": index, **fields(joint), "mass": mass, "sources": sources})
    masses = {joint: math.fsum(values) for joint, values in joints.items()}
    empirical_mass = math.fsum(masses.values())
    baseline_mass = masses.get(tuple(chosen[1:]), 0.0)
    report.update(empirical_support=len(contributions), joint_support=len(masses),
                  empirical_mass=empirical_mass, baseline_joint_mass=baseline_mass,
                  proposed_joint_mass=baseline_mass,
                  proposed_conditional_probability=baseline_mass / empirical_mass if empirical_mass else None,
                  mass_accounting_error=report["selected_word_mass"] - empirical_mass -
                                        report["smoothing_only_unattributed_mass"])
    for name, source in report["sources"].items():
        values = [values[name] for values in contributions.values() if name in values]
        source.update(support=len(values), mass=math.fsum(values))
    if word in {"EOS", "BOUNDARY", "BOUNDARY_CANDIDATE"}:
        report["fallback_reason"] = "reserved_or_synthetic_word"
    elif not masses:
        report["fallback_reason"] = ("smoothing_only" if report["smoothing_only_unattributed_mass"] > 0
                                     else "no_record_support")
    else:
        joint = min(masses, key=lambda value: (-masses[value], first[value]))
        report.update(proposed=fields(joint), proposed_joint_mass=masses[joint],
                      proposed_conditional_probability=masses[joint] / empirical_mass,
                      proposal_changed=joint != tuple(chosen[1:]))
    return report


class ObservedDecoder(Decoder):
    def __init__(self, model, document, scoring="full", detailed=True, *, lambda_val=None,
                 use_depletion_bonus=True, log_concepts=False, pointer_bonus=None,
                 context_policy=None, context_index=None, capture_dynamics=False,
                 state_noise=0.0, noise_seed=1, metadata_policy="independent", context_gate=None,
                 state_policy="legacy", capture_readout=False, word_readout=None, readout_weight=0.):
        _validate_metadata_policy(metadata_policy, pointer_bonus)
        self.metadata_policy = metadata_policy
        if state_policy not in {"legacy", "consumed_word"}:
            raise ValueError("state_policy must be legacy or consumed_word")
        if state_policy != "legacy" and (metadata_policy != "independent" or state_noise or pointer_bonus is not None):
            raise ValueError("consumed_word state requires independent metadata, no noise or pointer bonus")
        if word_readout is not None and (context_policy != "uniform" or context_gate is not None
                or metadata_policy != "independent" or detailed or scoring != "full"):
            raise ValueError("word_readout requires uniform context, independent metadata, no context gate and detailed=False")
        if word_readout is None and readout_weight != 0.:
            raise ValueError("readout_weight requires word_readout")
        self.state_policy, self.capture_readout = state_policy, capture_readout or word_readout is not None
        if type(use_depletion_bonus) is not bool:
            raise ValueError("use_depletion_bonus must be bool")
        config = replace(model.config, lambda_m=model.config.lambda_m if lambda_val is None else lambda_val,
                         beta_a=model.config.beta_a if use_depletion_bonus else 0.0)
        self.variants = score_variants(model, config) if detailed or scoring != "full" else {}
        if scoring != "full":
            config = self.variants[scoring].config
        if pointer_bonus is not None and (detailed or scoring != "full"):
            raise ValueError("Pointer diagnostic requires detailed=False and scoring=full")
        if context_gate is not None and context_policy != "uniform":
            raise ValueError("context_gate requires context_policy=uniform")
        memory = model.memory if pointer_bonus is None else PointerMemory(model.memory, pointer_bonus)
        if context_policy is not None:
            if pointer_bonus is not None or detailed or scoring != "full":
                raise ValueError("Context diagnostic requires no pointer_bonus, detailed=False and scoring=full")
            memory = (ContextMemory(model.memory, context_policy, context_index, gate=context_gate)
                      if word_readout is None else
                      WordReadoutMemory(model.memory, word_readout, readout_weight, context_index))
        super().__init__(memory, model.vectors, model.automaton, config, force_exact=True)
        self.model, self.document = model, [*document, EOS_TOKEN]
        self.rows, self.detailed, self.log_concepts = [], detailed, log_concepts
        self.capture_dynamics = capture_dynamics
        if not math.isfinite(state_noise) or state_noise < 0:
            raise ValueError("state_noise must be finite and nonnegative")
        self.state_noise, self.noise_rng = state_noise, np.random.default_rng(noise_seed)

    def run(self, document=None, mode="teacher_forcing", oracle_concept=False,
            oracle_boundary=True, p_noise=0.0, seed=None, state=None, max_steps=None, trace=True):
        if self.state_policy == "consumed_word":
            if oracle_concept or p_noise:
                raise ValueError("consumed_word state forbids oracle concepts and concept noise")
            state = ConsumedWordState(self.model) if state is None else state
            if not isinstance(state, ConsumedWordState):
                raise ValueError("consumed_word decoder requires ConsumedWordState")
        return super().run(document, mode, oracle_concept, oracle_boundary, p_noise, seed, state, max_steps, trace)

    def step(self, state, previous_node=None):
        noise_distance = 0.0
        if self.state_noise and np.linalg.norm(state.h):
            prior_h = state.h.copy()
            state.h = norm(state.h + self.noise_rng.normal(0, self.state_noise / math.sqrt(state.h.size), state.h.shape))
            noise_distance = float(np.linalg.norm(state.h - prior_h))
        if isinstance(self.memory, ContextMemory) and self.rows:
            self.memory.history = [*self.memory.history[-2:], state.last_word]
        state_digest = causal_state_digest(state)
        features = np.concatenate((state.h, self.key_function(state))) if self.capture_readout else None
        if isinstance(self.memory, WordReadoutMemory):
            self.memory.features = features
        chosen, token, info = super().step(state, previous_node)
        metadata = None
        if self.metadata_policy != "independent":
            metadata = empirical_joint_metadata(self.memory, info["retrieval"], chosen,
                                                key=self.key_function(state), previous_node=previous_node)
            metadata.update(policy=self.metadata_policy,
                            changed=self.metadata_policy == "joint" and metadata["proposal_changed"])
            if metadata["changed"]:
                proposed = metadata["proposed"]
                chosen = (chosen[0], proposed["role"], proposed["concept"], proposed["boundary"])
        position = len(self.rows)
        gold = self.document[position] if position < len(self.document) else None
        retrieval = info["retrieval"]
        pe, pm = retrieval.p_e[0], retrieval.probabilities[0]
        boundary = max(retrieval.probabilities[3], key=retrieval.probabilities[3].get)
        boundary_eos_override = bool(self.config.eos == "soft" and state.p == 0
                                     and state.boundary_pending)
        row = {"position": position, "causal_state_sha256": state_digest, "gold": gold.text if gold else None,
               "gold_upos": gold.upos if gold else None, "prediction": chosen[0] if chosen else None,
               "state": state.r, "depth": state.p, "length": state.length,
               "predicate": state.predicate, "coverage": info["coverage"], "n_r": state.n_r,
               "B_norm": float(np.linalg.norm(state.B)), "h_norm": float(np.linalg.norm(state.h)),
               "route": retrieval.route, "entropy": retrieval.entropy, "agreement": retrieval.agreement,
               "outdegree": len(self.memory.graph[previous_node]) if previous_node is not None else 0,
               "previous_node": previous_node, "node": retrieval.node,
               "effective_lambda_r": self.config.lambda_r if retrieval.route == "pointer" else 0.0,
               "winner_E": max(pe, key=pe.get), "winner_mixed": max(pm, key=pm.get),
               "e_support": len(pe), "mixed_support": sum(p > 0 for p in pm.values()),
               "eos_E_mass": pe.get("EOS", 0.0), "eos_mixed_mass": pm.get("EOS", 0.0),
               "boundary_vote": boundary, "eos_blocked": cfg_eos_invalid(state, boundary, self.config),
               "boundary_eos_override": boundary_eos_override,
               "concept_vote": int(max(retrieval.probabilities[2], key=retrieval.probabilities[2].get)),
               "concept_NONE_mass": retrieval.probabilities[2].get(NONE, 0.0),
               "concept_OTHER_mass": retrieval.probabilities[2].get(256, 0.0),
               "max_real_concept_mass": max((p for c, p in retrieval.probabilities[2].items() if c < 256), default=0.0),
               "entropy_pass": retrieval.entropy is not None and retrieval.entropy < self.config.theta_h,
               "agreement_pass": retrieval.agreement is not None and retrieval.agreement > self.config.theta_agree,
               "eos_block_reasons": [reason for reason, condition in (
                   ("nonempty_stack", state.p > 0), ("boundary_head", boundary != "EOS"),
                   ("no_predicate", state.predicate is None), ("coverage", info["coverage"] < self.config.theta_v))
                   if condition],
               "winner_has_E_support": bool(chosen and pe.get(chosen[0], 0) > 0),
               "nearest_cosine": float(retrieval.similarities[0]),
               "gold_in_topk": bool(gold and any(self.memory.records[int(i)].token.text == gold.text
                                                 for i in retrieval.indices)),
               "gold_E_mass": pe.get(gold.text, 0.0) if gold else None,
               "gold_mixed_mass": pm.get(gold.text, 0.0) if gold else None,
               "gold_in_train_vocabulary": bool(gold and gold.text in self.memory.tokens),
               "gold_head": head_metrics(self.automaton, state, gold, gold.role) if gold else None,
               "selected_head": head_metrics(self.automaton, state, token) if token else None,
               "top3": [[w, s] for w, s in list(info["scores"].items())[:3] if math.isfinite(s)]}
        if boundary_eos_override:
            row["eos_block_reasons"] = [reason for reason, condition in (
                ("nonempty_stack", state.p > 0), ("boundary_head", boundary != "EOS")) if condition]
        if features is not None:
            base = self.memory.retrieval_probabilities if isinstance(self.memory, WordReadoutMemory) else pm
            readout = self.memory.word_probabilities if isinstance(self.memory, WordReadoutMemory) else {}
            row["word_readout"] = {
                "features": features.tolist(), "base_prediction": max(base, key=base.get),
                "gold_retrieval_mass": base.get(gold.text, 0.) if gold else None,
                "gold_readout_mass": readout.get(gold.text, 0.) if gold else None,
                "weight": self.memory.weight if isinstance(self.memory, WordReadoutMemory) else 0.,
                "prediction_outside_retrieval": bool(chosen and base.get(chosen[0], 0.) == 0.)}
        if metadata is not None:
            row["metadata"] = metadata
        if self.state_noise:
            row["state_noise_l2"] = noise_distance
        if isinstance(self.memory, PointerMemory):
            pointer = dict(self.memory.query)
            gold_ids = [index for index, record in enumerate(self.memory.records) if gold and record.token.text == gold.text]
            pointer.update(
                successor_matches_gold=bool(gold and pointer["successor"] and pointer["successor"]["word"] == gold.text),
                previous_source_matches_teacher=bool(0 < position <= len(self.document) and pointer["previous_source"]
                    and pointer["previous_source"]["word"] == self.document[position - 1].text),
                gold_word_best_global_rank=min((int(self.memory.ranks[index]) for index in gold_ids), default=None),
                selected_source=self.memory.select_source(chosen[0] if chosen else None, retrieval),
                episodic_prediction_mass=pe.get(chosen[0], 0.0) if chosen else 0.0,
            )
            row["pointer"] = pointer
            row["nearest_cosine"] = float(self.memory.cosines[self.memory.global_order[0]])
        if isinstance(self.memory, ContextMemory):
            row["context"] = {**self.memory.query,
                              "oracle_support": bool(gold and gold.text in self.memory.context_probabilities),
                              "semantic_weight_auxiliary_fields": row["effective_lambda_r"],
                              "semantic_weight_final_word": (1 - self.memory.query["weight"]) * row["effective_lambda_r"]}
            if isinstance(self.memory, WordReadoutMemory):
                row["context"]["semantic_weight_final_word"] *= 1 - self.memory.weight
            row["effective_lambda_r"] = row["context"]["semantic_weight_final_word"]
            if self.memory.gate is not None:
                row["context"]["gold_base_mass"] = self.memory.base_probabilities.get(gold.text, 0.0) if gold else None
                row["context"]["gold_context_mass"] = self.memory.context_probabilities.get(gold.text, 0.0) if gold else None
        if self.log_concepts:
            row["gold_concept"] = self.model.vocabulary.concept(gold) if gold else None
            row["concept_top3"] = {
                "p_E": top_concepts(retrieval.p_e[2], self.model.vocabulary),
                "p_final": top_concepts(retrieval.probabilities[2], self.model.vocabulary),
                "p_S": top_concepts(retrieval.p_s[2], self.model.vocabulary) if retrieval.p_s else None,
            }
        if self.detailed:
            all_scores = {name: dec.scores(state, retrieval)[0] for name, dec in self.variants.items()}
            row["same_context_winners"] = {name: winner(scores, state, boundary, self.variants[name].config)
                                            for name, scores in all_scores.items()}
            episodic = replace(retrieval, probabilities=retrieval.p_e, route="global")
            eb = max(retrieval.p_e[3], key=retrieval.p_e[3].get)
            for name in ("full", "no_auto", "no_auto_no_depletion"):
                dec = self.variants[name]
                scores = dec.scores(state, episodic)[0]
                row["same_context_winners"]["E_only_" + name] = winner(scores, state, eb, dec.config)
            words = dict.fromkeys([row["winner_E"], row["prediction"], gold.text if gold else None, "EOS"])
            row["energies"] = {}
            for word in words:
                if word not in pm or pm[word] <= 0:
                    continue
                logp = math.log(pm[word])
                score = all_scores["full"].get(word, -math.inf)
                auto_score = all_scores["no_depletion_no_eos_control"].get(word, -math.inf)
                nod = all_scores["no_depletion"].get(word, -math.inf)
                noe = all_scores["no_eos_control"].get(word, -math.inf)
                row["energies"][word] = {
                    "log_p_memory": logp, "auto_delta": auto_score - logp if math.isfinite(auto_score) else None,
                    "depletion_delta": score - nod if math.isfinite(score) and math.isfinite(nod) else None,
                    "eos_delta": score - noe if math.isfinite(score) and math.isfinite(noe) else None,
                    "final": score if math.isfinite(score) else None,
                }
            if gold and position % 4 == 0:
                row["query_only_controls"] = query_controls(state, self.memory, gold.text)
        if self.capture_dynamics:
            key = state.key()
            similarities = np.clip(self.memory.keys @ key, -1, 1)
            scaled = self.config.gamma * similarities
            energy = -(float(scaled.max()) + math.log(float(np.exp(scaled - scaled.max()).mean()))) / self.config.gamma
            previous_keys = np.asarray([r["dynamics"]["key"] for r in self.rows])
            seen_ids = {i for r in self.rows for i in r["dynamics"]["indices"]}
            update = state.measurements[-1] if isinstance(state, ObservedState) and state.measurements else {}
            row["dynamics"] = {
                "h": state.h.tolist(), "key": key.tolist(), "indices": retrieval.indices.tolist(),
                "recurrent_sha256": recurrent_state_digest(state, getattr(self.memory, "history", []), previous_node),
                "memory_distance": float(1 - similarities.max()), "similarity_energy": energy,
                "history_distance": float(1 - np.clip((previous_keys @ key).max(), -1, 1)) if self.rows else None,
                "novel_record_fraction": sum(int(i) not in seen_ids for i in retrieval.indices) / len(retrieval.indices),
                "word_entropy": entropy(retrieval.probabilities[0].values()),
                "h_raw_norm": update.get("h_raw_norm"), "innovation_norm": update.get("innovation_norm"),
                "carry_norm": update.get("carry_norm"),
            }
        self.rows.append(row)
        return chosen, token, info


def summarize(rows, transitions):
    labelled = [r for r in rows if r["gold"] is not None]
    numeric = ("gold_E_mass", "gold_mixed_mass", "nearest_cosine", "effective_lambda_r", "entropy",
               "agreement", "coverage", "B_norm", "h_norm", "e_support", "mixed_support",
               "concept_NONE_mass", "concept_OTHER_mass", "max_real_concept_mass")
    result = {"steps": len(rows), "labelled_steps": len(labelled),
              "rates": {key: sum(bool(r[key]) for r in labelled) / len(labelled)
                        for key in ("gold_in_topk", "gold_in_train_vocabulary")}
              if labelled else {},
              "observed_prefix_accuracy": {name: sum(r[name] == r["gold"] for r in labelled) / len(labelled)
                           for name in ("winner_E", "winner_mixed", "prediction")} if labelled else {},
              "measurements": {key: distribution(r[key] for r in rows) for key in numeric},
              "routes": dict(Counter(r["route"] for r in rows)),
              "states": dict(Counter(r["state"] for r in rows)),
              "predicted_words": dict(Counter(r["prediction"] for r in rows)),
              "winner_has_E_support_rate": sum(r["winner_has_E_support"] for r in rows) / max(1, sum(r["prediction"] is not None for r in rows)),
              "concept_votes": dict(Counter(r["concept_vote"] for r in rows)),
              "gate_counts": {"previous_node": sum(r["previous_node"] is not None for r in rows),
                              "has_outgoing": sum(r["outdegree"] > 0 for r in rows),
                              "entropy_pass": sum(r["entropy_pass"] for r in rows),
                              "agreement_pass": sum(r["agreement_pass"] for r in rows)},
              "gold_EOS": [r for r in rows if r["gold"] == "EOS"]}
    variants = {name for r in labelled for name in r.get("same_context_winners", {})}
    result["same_context_controls"] = {}
    for name in sorted(variants):
        eligible = [r for r in labelled if name in r.get("same_context_winners", {})]
        result["same_context_controls"][name] = {
            "n": len(eligible), "correct": sum(r["same_context_winners"][name] == r["gold"] for r in eligible),
            "flips_from_full": sum(r["same_context_winners"][name] != r["same_context_winners"]["full"] for r in eligible),
            "rescued_E_hits": sum(r["winner_E"] == r["gold"] and r["same_context_winners"]["full"] != r["gold"]
                                  and r["same_context_winners"][name] == r["gold"] for r in eligible)}
    result["gold_by_upos"] = {}
    for upos in sorted({r["gold_upos"] for r in labelled}):
        subset = [r for r in labelled if r["gold_upos"] == upos]
        result["gold_by_upos"][upos] = {"n": len(subset), "E_correct": sum(r["winner_E"] == r["gold"] for r in subset),
                                          "final_correct": sum(r["prediction"] == r["gold"] for r in subset)}
    result["heads"] = {}
    for name in ("gold_head", "selected_head"):
        heads = [r[name] for r in rows if r[name]]
        result["heads"][name] = {key: distribution(h[key] for h in heads)
                                 for key in ("pi_max", "pi_entropy", "pi_manual_target", "pi_gold_role", "chi_max")}
        result["heads"][name]["pi_argmax"] = dict(Counter(h["pi_argmax"] for h in heads))
        result["heads"][name]["chi_argmax"] = dict(Counter(h["chi_argmax"] for h in heads))
    result["transitions"] = {"n": len(transitions), "events": dict(Counter(t["event"] for t in transitions)),
                              "significant_blockers": dict(Counter(b for t in transitions for b in t["significant_blockers"])),
                              "input_concepts": dict(Counter(t["concept"] for t in transitions)),
                              "head_pi_argmax": dict(Counter(t["head"]["pi_argmax"] for t in transitions)),
                              "head_chi_argmax": dict(Counter(t["head"]["chi_argmax"] for t in transitions))}
    for key in ("h_norm", "B_norm", "h_raw_norm", "innovation_norm", "carry_norm", "h_cos_previous",
                "B_cos_previous", "key_cos_previous", "debit", "unbind_current_filler_cos"):
        result["transitions"][key] = distribution(t[key] for t in transitions)
    result["transitions"]["B_cos_by_event"] = {
        event: distribution(t["B_cos_previous"] for t in transitions if t["event"] == event)
        for event in sorted({t["event"] for t in transitions})}
    controls = [r for r in labelled if "query_only_controls" in r]
    result["query_only_controls"] = {}
    for name in ("full", "no_HRR", "no_SSM", "no_local", "no_structure"):
        subset = [r for r in controls if not r["query_only_controls"][name].get("zero_query")]
        result["query_only_controls"][name] = {
            "n": len(subset), "correct": sum(r["query_only_controls"][name]["winner"] == r["gold"] for r in subset),
            "support": sum(r["query_only_controls"][name]["gold_in_topk"] for r in subset),
            "cos_full": distribution(r["query_only_controls"][name]["cos_full"] for r in subset),
            "winner_flips": sum(r["query_only_controls"][name]["winner"] != r["query_only_controls"]["full"]["winner"]
                                for r in subset)}
    return result


def observe(model, documents, mode, scoring="full", gold_replay=False, detailed=True, max_steps=128,
            use_oracle_concept=False, oracle_boundary=True, *, lambda_val=None,
            use_depletion_bonus=True, concept_log_docs=0, pointer_bonus=None, context_policy=None, capture_dynamics=False,
            state_noise=0.0, noise_seed=1, metadata_policy="independent", context_gate=None,
            state_policy="legacy", capture_readout=False, word_readout=None, readout_weight=0.):
    _validate_metadata_policy(metadata_policy, pointer_bonus)
    if state_policy == "consumed_word" and (gold_replay or use_oracle_concept):
        raise ValueError("consumed_word state forbids gold replay and oracle concepts")
    if type(use_oracle_concept) is not bool:
        raise ValueError("use_oracle_concept must be bool")
    rows, transitions, results = [], [], []
    offset = 0
    reconstruction = []
    context_index = EpisodeContexts(model.memory) if context_policy is not None else None
    for doc_id, document in enumerate(documents):
        state = ConsumedWordState(model) if state_policy == "consumed_word" else ObservedState(model)
        decoder = ObservedDecoder(model, document, scoring, detailed, lambda_val=lambda_val,
                                  use_depletion_bonus=use_depletion_bonus, log_concepts=doc_id < concept_log_docs,
                                  pointer_bonus=pointer_bonus, context_policy=context_policy, context_index=context_index,
                                  capture_dynamics=capture_dynamics, state_noise=state_noise, noise_seed=noise_seed + doc_id,
                                  metadata_policy=metadata_policy, context_gate=context_gate, state_policy=state_policy,
                                  capture_readout=capture_readout, word_readout=word_readout, readout_weight=readout_weight)
        if gold_replay:
            previous = None
            for position, (token, fields) in enumerate(zip([*document, EOS_TOKEN], gold_fields(document, model.vocabulary))):
                if documents is model.training_documents:
                    reconstruction.append(float(np.max(np.abs(state.key() - model.memory.keys[offset + position]))))
                _, _, info = decoder.step(state, previous)
                previous = info["retrieval"].node
                if token.text != "EOS":
                    update = state.advance(token, predicted_role=fields[1], predicted_concept=fields[2], boundary=fields[3] == "BOUNDARY")
                    state.last_word = token.text
                    if update["boundary"]:
                        previous = None
            results.append({"termination": "gold_state_replay", "steps": len(decoder.rows)})
        else:
            result = decoder.run(document, mode, oracle_concept=use_oracle_concept, oracle_boundary=oracle_boundary,
                                 p_noise=0, max_steps=max_steps, state=state, trace=False)
            results.append({key: result[key] for key in ("termination", "steps", "counters", "predictions")})
        for position, row in enumerate(decoder.rows):
            row["document"] = doc_id
            row["used_concept"] = state.measurements[position]["concept"] if position < len(state.measurements) else None
        for position, transition in enumerate(state.measurements):
            transition.update(document=doc_id, position=position)
        rows.extend(decoder.rows)
        transitions.extend(state.measurements)
        offset += len(document) + 1
    summary = summarize(rows, transitions)
    expected = sum(len(document) + 1 for document in documents)
    emitted = [len(r.get("predictions", [None] * r["steps"])) for r in results]
    extra = sum(max(0, n - len(document) - 1) for n, document in zip(emitted, documents))
    missing = sum(max(0, len(document) + 1 - n) for n, document in zip(emitted, documents))
    correct = sum(r["prediction"] == r["gold"] for r in rows if r["gold"] is not None)
    summary["full_prediction_accuracy"] = {"Acc_w": correct / (expected + extra), "correct": correct,
                                            "denominator": expected + extra, "gold_positions": expected,
                                            "missing_predictions": missing, "extra_predictions": extra}
    summary["word_hits_by_target"] = {}
    for name, eos in (("EOS", True), ("non_EOS", False)):
        subset = [row for row in rows if row["gold"] is not None and (row["gold"] == "EOS") == eos]
        summary["word_hits_by_target"][name] = {
            "observed_positions": len(subset),
            "gold_positions": len(documents) if eos else expected - len(documents),
            **{key: sum(row[key] == row["gold"] for row in subset)
               for key in ("winner_E", "winner_mixed", "prediction")},
        }
    return {"summary": summary, "rows": rows, "transitions": transitions,
            "protocol": {"mode": mode, "scoring": scoring, "gold_state_replay": gold_replay,
                         "use_oracle_concept": use_oracle_concept,
                         **({"state_policy": state_policy, "state_input": "consumed surface -> bank lexicon or surface-only OOV; frozen automaton event role"}
                            if state_policy != "legacy" else {}),
                         **({"word_readout": {"weight": readout_weight, "kind": word_readout["kind"]}}
                            if word_readout is not None else {}),
                         "concept_input": "consumed_bank_lexical" if state_policy == "consumed_word"
                                          else "gold_past_token" if gold_replay or (use_oracle_concept and mode == "teacher_forcing")
                                          else "own_consumed_token_lexical" if use_oracle_concept
                                          else "selected_word_empirical_joint" if metadata_policy == "joint" else "memory_vote",
                         **({"metadata_policy": metadata_policy,
                             "metadata_rule": "selected-word empirical train joint; Laplace word mass left unattributed; reserved/unsupported retain baseline"}
                            if metadata_policy != "independent" else {}),
                         **({"context_gate": context_gate} if context_gate is not None else {}),
                         "lambda_val": decoder.config.lambda_m, "use_depletion_bonus": use_depletion_bonus,
                         "pointer_bonus": pointer_bonus,
                         "scorer_changes": {key: value for key, value in asdict(decoder.config).items()
                                            if value != getattr(model.config, key)},
                         "state_config_unchanged": True, "concept_log_docs": min(concept_log_docs, len(documents)),
                         "oracle_boundary": oracle_boundary, "max_steps": max_steps,
                         **({"state_noise": state_noise, "noise_seed": noise_seed,
                             "noise_rule": "nonzero h += N(0, sigma/sqrt(d)), then normalize, before each selection"}
                            if state_noise else {}),
                         "diagnostic_backend": "exact", "configured_k": model.memory.config.k_mem,
                         "effective_k": min(model.memory.config.k_mem, len(model.memory.records))},
            "documents": results, "train_key_reconstruction_max_error": max(reconstruction) if reconstruction else None}


def run_v201(model, documents, concept_log_docs=10):
    if type(concept_log_docs) is not int or not 1 <= concept_log_docs <= len(documents):
        raise ValueError("concept_log_docs must select between one and all dev documents")
    runs = {}
    for oracle in (False, True):
        for scoring, coefficient, bonus in (("full", None, True), ("no_auto", 0.0, True),
                                            ("no_bonus", None, False), ("no_auto_no_bonus", 0.0, False)):
            name = ("oracle" if oracle else "memory") + "_" + scoring
            result = observe(model, documents, "teacher_forcing", detailed=False,
                             use_oracle_concept=oracle, lambda_val=coefficient,
                             use_depletion_bonus=bonus, concept_log_docs=concept_log_docs)
            if set(result["protocol"]["scorer_changes"]) - {"lambda_m", "beta_a"}:
                raise AssertionError("Unexpected v2.0.1 scoring intervention")
            runs[name] = result
            print(json.dumps({"run": name, "accuracy": result["summary"]["full_prediction_accuracy"],
                              "hits": result["summary"]["word_hits_by_target"],
                              "events": result["summary"]["transitions"]["events"]}), flush=True)
    logged = [row for row in runs["memory_full"]["rows"] if "concept_top3" in row]
    none_condition = {
        "source": "runs.memory_full.rows; first concept_log_docs documents, including EOS",
        "threshold": 0.99, "n": len(logged),
        "above_threshold": sum(row["concept_NONE_mass"] > .99 for row in logged),
        "condition_met": bool(logged) and all(row["concept_NONE_mass"] > .99 for row in logged),
        "NONE_probability": distribution(row["concept_NONE_mass"] for row in logged),
        "non_EOS_NONE_probability": distribution(row["concept_NONE_mass"] for row in logged if row["gold"] != "EOS"),
        "beta_C_present": False, "NONE_mask_applied": False, "temperature_changed": False,
    }
    return {"diagnostic_version": "2.0.1", "runs": runs, "concept_collapse_condition": none_condition,
            "protocol": {
                "training": "none; frozen saved weights", "test_evaluated": False,
                "dev": "matched teacher forcing; diagnostic, not acceptance", "oracle_boundary": True, "noise": 0,
                "factorial": "oracle concept on/off x automaton score on/off x depletion score on/off",
                "use_oracle_concept": "gold concept only AFTER predicting this position; predicted roles unchanged",
                "oracle_scope": "existing State.advance concept input to HRR, debit gate, SSM and local events",
                "lambda_val": "maps to existing decoder Config.lambda_m; automaton transitions stay enabled",
                "use_depletion_bonus": "false maps to scorer beta_a=0; state depletion and loop guard stay enabled",
                "EOS": "no changes to penalties, eligibility, stack, boundary semantics or length guard",
                "concept_probabilities": "normalized exp(gamma * neighbor cosine) field votes; pointer E/S mixture, not Hopfield",
                "concept_top3": "actual p_E, p_final and optional p_S; labels are [lemma, UPOS]; no fabricated logits",
                "concept_log_docs": concept_log_docs, "max_steps": 128,
                "observation_state": "weights/numerical state unchanged; query telemetry counters are incremented",
                "raw_argmax": "reported separately from decoder hits, split EOS/non-EOS; not an eligible decoder output",
            }}


def pointer_probe(rows, count, k):
    samples = [{"document": row["document"], "position_t": row["position"] - 1,
                "gold_next": row["gold"], "prediction_next": row["prediction"], **row["pointer"]}
               for row in rows if row["position"] > 0][:count]
    if len(samples) != count:
        raise ValueError("Not enough within-document TF transitions for the pointer probe")
    valid = [row for row in samples if row["successor"] is not None]
    missed = [row for row in valid if not row["successor_in_global_topk"]]
    useful = [row for row in missed if row["successor_matches_gold"]]
    return {"rows": samples, "summary": {
        "positions": len(samples), "sources": sum(row["previous_source"] is not None for row in samples),
        "valid_successors": len(valid), "inside_topk": len(valid) - len(missed), "outside_topk": len(missed),
        "global_rank": distribution(row["successor_global_rank"] for row in valid),
        "outside_global_rank": distribution(row["successor_global_rank"] for row in missed),
        "successor_matches_gold": sum(row["successor_matches_gold"] for row in valid),
        "correct_successor_outside_topk": len(useful),
        "correct_successor_word_absent_from_topk": sum(row["gold_word_best_global_rank"] > k for row in useful),
        "previous_source_matches_teacher": sum(row["previous_source_matches_teacher"] for row in samples),
        "correct_non_EOS_successor_outside_topk": sum(row["gold_next"] != "EOS" for row in useful),
    }}


def run_v202(model, documents, probe_positions=100, pointer_bonus=5.0):
    if type(probe_positions) is not int or not 1 <= probe_positions <= 100:
        raise ValueError("pointer probe_positions must be between 1 and 100")
    PointerMemory(model.memory, pointer_bonus)
    baseline = observe(model, documents, "teacher_forcing", detailed=False, lambda_val=0.0,
                       use_depletion_bonus=False, pointer_bonus=0.0)
    probe = pointer_probe(baseline["rows"], probe_positions, model.memory._k(None))
    condition = probe["summary"]["correct_successor_outside_topk"] > 0
    print(json.dumps({"pointer_probe_summary": probe["summary"], "bonus_condition_met": condition}), flush=True)
    for row in probe["rows"]:
        print(json.dumps({"pointer_probe": {key: row[key] for key in (
            "document", "position_t", "previous_source", "successor", "successor_global_rank",
            "successor_in_global_topk", "gold_next", "successor_matches_gold", "gold_word_best_global_rank")}}), flush=True)
    runs = {"global_no_auto_no_bonus": baseline,
            "pointer_no_auto_no_bonus": observe(
                model, documents, "teacher_forcing", detailed=False, lambda_val=0.0,
                use_depletion_bonus=False, pointer_bonus=pointer_bonus)}
    for name, result in runs.items():
        if set(result["protocol"]["scorer_changes"]) - {"lambda_m", "beta_a"}:
            raise AssertionError("Unexpected v2.0.2 scoring intervention")
        print(json.dumps({"run": name, "accuracy": result["summary"]["full_prediction_accuracy"],
                          "hits": result["summary"]["word_hits_by_target"]}), flush=True)
    return {"diagnostic_version": "2.0.2", "runs": runs, "pointer_probe": probe,
            "bonus_condition": {"condition_met": condition, "diagnostic_control_executed": True,
                                "condition": "at least one actual predicted-word successor matches next gold and is outside global topK",
                                "production_changed": False, "not_acceptance": True},
            "protocol": {
                "training": "none; frozen saved weights", "test_evaluated": False,
                "dev": "same teacher-forcing documents as v2.0.1; diagnostic, not acceptance",
                "memory_records": len(model.memory.records), "train_documents": len(model.training_documents),
                "oracle_boundary": True, "use_oracle_concept": False, "noise": 0,
                "lambda_val": 0.0, "use_depletion_bonus": False, "pointer_bonus": pointer_bonus,
                "bonus_log_weight": model.memory.config.gamma * pointer_bonus,
                "source_selection": "highest effective-score E topK record supporting chosen word; ties lowest row id; no source if unsupported",
                "successors": "one original train next(i), same document and position+1; EOS terminal; punctuation-to-EOS retained",
                "source_reset": "new dev document or unsupported prediction; no cross-document links; no gold-based re-anchoring",
                "probe_sampling": "first within-document TF transitions, including missing sources/successors; 1-based global ranks",
                "bonus_location": "raw cosine + bonus before global topK, then gamma weighting; raw cosines remain separately logged",
                "semantic_router": "existing node graph, gates and lambda_r unchanged; distinct from episodic record pointer",
                "scope": "single-record RetoMaton-inspired diagnostic, not full cluster traversal or retrieval acceleration",
                "control_policy": "requested bonus benchmark runs even if useful-successor condition fails; not a production promotion",
                "EOS": "penalties, eligibility, stack, boundary semantics and length guard unchanged",
                "observation_state": "query telemetry changes; banks and learned weights remain frozen",
            }}


class EpisodeContexts:
    def __init__(self, bank):
        self.bank = bank
        contexts = defaultdict(list)
        history, previous = [], None
        for index, record in enumerate(bank.records):
            if (previous is None or previous.token.text == "EOS" or previous.boundary == "EOS"
                    or record.document != previous.document or record.position != previous.position + 1):
                history = []
            for order in range(1, min(3, len(history)) + 1):
                contexts[tuple(history[-order:])].append(index)
            history = [*history[-2:], record.token.text]
            previous = record
        self.contexts = {key: tuple(ids) for key, ids in contexts.items()}

    def candidates(self, history, order=None):
        orders = [order] if order is not None else range(min(3, len(history)), 0, -1)
        for size in orders:
            if 0 < size <= len(history):
                ids = self.contexts.get(tuple(history[-size:]), ())
                if ids:
                    return size, ids
        return 0, ()

    def probabilities(self, ids, key, weighted):
        similarities = (np.clip(self.bank.keys[list(ids)] @ _normalize(key), -1, 1)
                        if weighted else np.zeros(len(ids)))
        return self.bank._episode(np.asarray(ids, dtype=np.int64), similarities)[0]


CONTEXT_GATE_FEATURES = ("order", "log_occurrences", "log_documents", "context_entropy",
                         "context_top_mass", "base_entropy", "base_top_mass", "same_winner", "nearest_cosine")


def context_gate_features(bank, base, order, ids, probabilities):
    return [float(order), math.log1p(len(ids)),
            math.log1p(len({bank.records[i].document for i in ids})), entropy(probabilities.values()),
            max(probabilities.values(), default=0.0), entropy(base.probabilities[0].values()),
            max(base.probabilities[0].values()),
            float(bool(probabilities) and max(probabilities, key=probabilities.get) == base.prediction[0]),
            float(base.similarities[0])]


def context_gate_weight(features, gate):
    if gate["kind"] == "constant":
        return gate["alpha"]
    values = (np.asarray(features) - gate["mean"]) / gate["scale"]
    weights = np.asarray(gate["weights"])
    logit = float(values @ weights[:-1] + weights[-1])
    return float(np.clip(.05 + .9 * np.exp(-np.logaddexp(0, -logit)), .05, .95))


def validate_context_gate(gate):
    if not isinstance(gate, dict):
        raise ValueError("context_gate must be a fitted gate dictionary")
    if gate.get("kind") == "constant":
        alpha = gate.get("alpha")
        if isinstance(alpha, bool) or not isinstance(alpha, (float, int)) or not .05 <= alpha <= .95:
            raise ValueError("context_gate alpha must be in [.05, .95]")
    elif gate.get("kind") == "adaptive":
        width = len(CONTEXT_GATE_FEATURES)
        try:
            arrays = [np.asarray(gate[name]) for name in ("mean", "scale", "weights")]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid context_gate arrays") from error
        if (any(a.shape != (n,) or a.dtype.kind not in "fiu" or not np.isfinite(a).all()
                for a, n in zip(arrays, (width, width, width + 1)))
                or np.any(arrays[1] <= 0) or gate.get("features") != list(CONTEXT_GATE_FEATURES)):
            raise ValueError("Invalid context_gate feature schema or numerical parameters")
    else:
        raise ValueError("Unknown context_gate kind")


class ContextMemory:
    def __init__(self, bank, policy, contexts=None, *, gate=None):
        if policy not in {"uniform", "cosine", "bigram", "markov"}:
            raise ValueError("Unknown context policy")
        if gate is not None:
            if policy != "uniform":
                raise ValueError("context_gate requires uniform context")
            validate_context_gate(gate)
        self.bank, self.policy, self.gate = bank, policy, gate
        self.contexts = contexts if contexts is not None else EpisodeContexts(bank)
        self.history = []

    def __getattr__(self, name):
        return getattr(self.bank, name)

    def retrieve(self, key, previous_node=None, use_semantic=None, force_exact=True):
        base = self.bank.retrieve(key, previous_node, use_semantic, force_exact=force_exact)
        order, ids = self.contexts.candidates(self.history, 1 if self.policy == "bigram" else None)
        if self.policy == "markov" and not ids:
            ids = tuple(range(len(self.records)))
        weighted = self.policy in {"cosine", "bigram"}
        pc = self.contexts.probabilities(ids, key, weighted) if ids else {}
        alpha = (1.0 if self.policy == "markov" else .5) if ids else 0.0
        features = context_gate_features(self.bank, base, order, ids, pc) if self.gate is not None else None
        if self.gate is not None and ids:
            alpha = context_gate_weight(features, self.gate)
        self.base_probabilities = base.probabilities[0]
        self.context_probabilities = pc
        self.query = {"policy": self.policy, "history": list(self.history), "order": order,
                      "candidate_ids": list(ids), "candidate_count": len(ids), "weight": alpha,
                      "raw_prediction": max(pc, key=pc.get) if pc else None,
                      "global_fallback": order == 0,
                      "fallback_kind": ("unigram" if self.policy == "markov" else "original_E_S") if order == 0 else None,
                      "entropy": entropy(pc.values())}
        if features is not None:
            self.query["gate_features"] = features
        if not ids:
            return base
        words = set(base.probabilities[0]) | set(pc)
        mixed = {w: (1 - alpha) * base.probabilities[0].get(w, 0.0) + alpha * pc.get(w, 0.0) for w in words}
        tie = (lambda w: repr(w)) if self.policy == "markov" else (lambda w: self._field_ranks[0][w])
        mixed = dict(sorted(mixed.items(), key=lambda item: (-item[1], tie(item[0]))))
        probabilities = (mixed, *base.probabilities[1:])
        self.query["raw_prediction"] = min(pc, key=lambda w: (-pc[w], tie(w)))
        return replace(base, probabilities=probabilities,
                       prediction=tuple(max(p, key=p.get) for p in probabilities))


def word_readout_log_probabilities(features, readout):
    bias = np.asarray(readout["bias"])
    if readout["kind"] == "frequency":
        logits = np.broadcast_to(bias, (*np.asarray(features).shape[:-1], bias.size)).copy()
    else:
        values = (np.asarray(features) - readout["mean"]) / readout["scale"]
        logits = values @ np.asarray(readout["weights"]) / math.sqrt(values.shape[-1]) + bias
    logits = logits - logits.max(axis=-1, keepdims=True)
    return logits - np.log(np.exp(logits).sum(axis=-1, keepdims=True))


def fit_word_readout(rows, words, *, kind="linear", epochs=120, l2=.01, shuffle_seed=None):
    if kind not in {"linear", "frequency"} or type(epochs) is not int or epochs < 0 or not math.isfinite(l2) or l2 < 0:
        raise ValueError("Invalid word readout fitting options")
    if not words or len(set(words)) != len(words):
        raise ValueError("Readout words must be nonempty and unique")
    indices = {word: i for i, word in enumerate(words)}
    samples = [row for row in rows if row["gold"] in indices]
    if not samples:
        raise ValueError("Word readout requires in-vocabulary training targets")
    targets = np.asarray([indices[row["gold"]] for row in samples])
    counts = np.bincount(targets, minlength=len(words))
    bias = np.log((counts + .5) / (len(samples) + .5 * len(words)))
    report = {"kind": kind, "words": list(words), "fit_rows": len(samples),
              "oov_fit_rows": sum(row["gold"] is not None and row["gold"] not in indices for row in rows),
              "prior_pseudocount": .5, "target_counts": counts.tolist(), "shuffle_seed": shuffle_seed}
    if kind == "frequency":
        return {**report, "bias": bias.tolist(), "parameter_count": len(words)}
    features = np.asarray([row["word_readout"]["features"] for row in samples], dtype=float)
    if features.ndim != 2 or not features.shape[1] or not np.isfinite(features).all():
        raise ValueError("Readout features must be a finite matrix")
    mean, scale = features.mean(axis=0), features.std(axis=0)
    scale[scale < 1e-8] = 1.
    design = (features - mean) / scale / math.sqrt(features.shape[1])
    if shuffle_seed is not None:
        targets = targets[np.random.default_rng(shuffle_seed).permutation(len(targets))]
    weights = np.zeros((design.shape[1], len(words)))

    def objective(w, b):
        logits = design @ w + b
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        normalizer = probabilities.sum(axis=1, keepdims=True)
        loss = float(np.mean(np.log(normalizer[:, 0]) - logits[np.arange(len(targets)), targets])
                     + .5 * l2 * np.square(w).sum())
        residual = probabilities / normalizer
        residual[np.arange(len(targets)), targets] -= 1.
        residual /= len(targets)
        return loss, design.T @ residual + l2 * w, residual.sum(axis=0)

    loss, dw, db = objective(weights, bias)
    losses = [loss]
    for _ in range(epochs):
        squared = float(np.square(dw).sum() + db @ db)
        if squared <= 1e-18:
            break
        step = 1.
        for _ in range(30):
            candidate_w, candidate_b = weights - step * dw, bias - step * db
            next_loss, next_dw, next_db = objective(candidate_w, candidate_b)
            if next_loss <= loss - 1e-4 * step * squared:
                break
            step *= .5
        else:
            raise ArithmeticError("Word readout line search failed")
        weights, bias, loss, dw, db = candidate_w, candidate_b, next_loss, next_dw, next_db
        losses.append(loss)
    return {**report, "features": "h_then_key", "mean": mean.tolist(), "scale": scale.tolist(),
            "weights": weights.tolist(), "bias": bias.tolist(), "l2": l2,
            "feature_normalization": "train-IV standardization divided by sqrt(feature width)",
            "parameter_count": weights.size + bias.size, "epochs_budget": epochs,
            "epochs_completed": len(losses) - 1, "losses": losses,
            "objective": "IV softmax NLL + L2 on W only; OOV excluded, no relabeling as UNK"}


class WordReadoutMemory(ContextMemory):
    def __init__(self, bank, readout, weight, contexts=None):
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 0. <= weight <= 1.:
            raise ValueError("readout_weight must be in [0, 1]")
        if (not isinstance(readout, dict) or readout.get("kind") not in {"linear", "frequency"}
                or readout.get("words") != list(bank.vocabulary[0])):
            raise ValueError("Word readout must match the frozen bank vocabulary")
        width, size = bank.config.d_hidden + bank.config.d_z, len(bank.vocabulary[0])
        shapes = {"bias": (size,)}
        if readout["kind"] == "linear":
            if readout.get("features") != "h_then_key":
                raise ValueError("Invalid word readout features")
            shapes.update(mean=(width,), scale=(width,), weights=(width, size))
        parameters = dict(readout)
        for name, shape in shapes.items():
            raw = np.asarray(readout.get(name), dtype=object)
            value = np.asarray(readout.get(name))
            if (any(isinstance(item, (bool, np.bool_)) for item in raw.flat)
                    or value.shape != shape or value.dtype.kind not in "fiu" or not np.isfinite(value).all()):
                raise ValueError("Invalid word readout numerical parameters")
            parameters[name] = _readonly(value)
        if "scale" in shapes and np.any(parameters["scale"] <= 0):
            raise ValueError("Word readout scale must be positive")
        super().__init__(bank, "uniform", contexts)
        self.readout, self.weight = parameters, float(weight)

    def retrieve(self, key, previous_node=None, use_semantic=None, force_exact=True):
        base = super().retrieve(key, previous_node, use_semantic, force_exact)
        self.retrieval_probabilities = base.probabilities[0]
        if not self.weight:
            self.word_probabilities = {}
            return base
        probabilities = np.exp(word_readout_log_probabilities(self.features, self.readout))
        if not np.isfinite(probabilities).all():
            raise ArithmeticError("Word readout softmax is nonfinite")
        self.word_probabilities = dict(zip(self.readout["words"], map(float, probabilities)))
        mixed = {word: (1 - self.weight) * self.retrieval_probabilities.get(word, 0.) + self.weight * p
                 for word, p in self.word_probabilities.items()}
        mixed = dict(sorted(mixed.items(), key=lambda item: (-item[1], self._field_ranks[0][item[0]])))
        fields = (mixed, *base.probabilities[1:])
        return replace(base, probabilities=fields, prediction=tuple(max(p, key=p.get) for p in fields))


def collect_word_readout_rows(model, documents):
    rows = []
    contexts = EpisodeContexts(model.memory)
    for doc_id, document in enumerate(documents):
        state = ConsumedWordState(model)
        decoder = ObservedDecoder(model, document, detailed=False, lambda_val=0., use_depletion_bonus=False,
                                  context_policy="uniform", context_index=contexts,
                                  state_policy="consumed_word", capture_readout=True)
        previous = None
        for token in (*document, EOS_TOKEN):
            _, _, info = decoder.step(state, previous)
            previous = info["retrieval"].node
            decoder.rows[-1]["document"] = doc_id
            if token.text != "EOS":
                state.advance(token, boundary=token.text in HARD)
                state.last_word = token.text
                if token.text in HARD and state.p == 0:
                    previous = None
        rows.extend(decoder.rows)
    return rows


def word_readout_likelihood(rows, readout=None, weight=0.):
    targets = [row for row in rows if row["gold"] is not None]
    base = np.asarray([row["word_readout"]["gold_retrieval_mass"] for row in targets])
    log_readout = np.full(len(targets), -np.inf)
    if readout is not None and weight:
        indices = {word: i for i, word in enumerate(readout["words"])}
        logp = word_readout_log_probabilities([row["word_readout"]["features"] for row in targets], readout)
        for i, row in enumerate(targets):
            if row["gold"] in indices:
                log_readout[i] = logp[i, indices[row["gold"]]]
    # Likelihood measures the float64 distribution actually passed to the decoder.
    masses = base if weight == 0 else (1 - weight) * base + weight * np.exp(log_readout)
    mixed = np.full(len(targets), -np.inf)
    np.log(masses, out=mixed, where=masses > 0)
    result = {}
    for group, eos in (("all", None), ("non_EOS", False), ("EOS", True)):
        mask = np.asarray([eos is None or (row["gold"] == "EOS") == eos for row in targets], dtype=bool)
        iv = np.asarray([row["gold_in_train_vocabulary"] for row in targets], dtype=bool) & mask
        supported = mask & np.isfinite(mixed)
        result[group] = {
            "observed_targets": int(mask.sum()), "in_vocabulary": int(iv.sum()),
            "out_of_vocabulary": int((mask & ~iv).sum()), "supported": int(supported.sum()),
            "in_vocabulary_zero_mass": int((iv & ~supported).sum()),
            "zero_mass": int((mask & ~supported).sum()),
            "conditional_supported_nll": float(-mixed[supported].mean()) if supported.any() else None,
            "in_vocabulary_nll": float(-mixed[iv].mean()) if iv.any() and np.isfinite(mixed[iv]).all() else None,
            "in_vocabulary_nll_is_infinite": bool(np.any(iv & ~supported)),
            "full_nll": float(-mixed[mask].mean()) if mask.any() and np.isfinite(mixed[mask]).all() else None,
            "full_nll_is_infinite": bool(np.any(mask & ~supported))}
    return result


def word_readout_feature_report(rows, readout):
    features = np.asarray([row["word_readout"]["features"] for row in rows])
    weights, bias = np.asarray(readout["weights"]), np.asarray(readout["bias"])
    effect = ((features - readout["mean"]) / readout["scale"]) @ weights / math.sqrt(features.shape[1])
    words = np.asarray(readout["words"])
    predictions = words[np.argmax(effect + bias, axis=1)]
    ordinary = np.flatnonzero(words != "EOS")
    ordinary_predictions = words[ordinary[np.argmax((effect + bias)[:, ordinary], axis=1)]]
    bias_word = str(words[np.argmax(bias)])
    ordinary_bias = str(words[ordinary[np.argmax(bias[ordinary])]])
    return {"positions": len(rows), "bias_logit_range": float(np.ptp(bias)),
            "feature_logit_range": distribution(np.ptp(effect, axis=1)),
            "feature_logit_std": distribution(effect.std(axis=1)),
            "raw_head_winner_counts": dict(Counter(predictions.tolist())),
            "raw_non_EOS_winner_counts": dict(Counter(ordinary_predictions.tolist())),
            "bias_winner": bias_word, "bias_non_EOS_winner": ordinary_bias,
            "raw_argmax_changed_vs_bias": int(np.sum(predictions != bias_word)),
            "raw_non_EOS_argmax_changed_vs_bias": int(np.sum(ordinary_predictions != ordinary_bias)),
            "scope": "raw head logits only; non-EOS argmax is a diagnostic, not decoder eligibility or intervention"}


def fit_context_gate(rows, *, epochs=300, l2=.01, shuffle_seed=None):
    samples = [row["context"] for row in rows if row["gold"] is not None
               and row["context"]["candidate_count"] > 0
               and row["context"]["gold_base_mass"] + row["context"]["gold_context_mass"] > 0]
    if not samples:
        raise ValueError("Context gate requires supported training targets with context candidates")
    features = np.asarray([row["gate_features"] for row in samples])
    if shuffle_seed is not None:
        features = features[np.random.default_rng(shuffle_seed).permutation(len(features))]
    mean, scale = features.mean(axis=0), features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    design = np.column_stack(((features - mean) / scale, np.ones(len(samples))))
    base = np.asarray([row["gold_base_mass"] for row in samples])
    difference = np.asarray([row["gold_context_mass"] for row in samples]) - base

    def objective(weights):
        sigmoid = np.exp(-np.logaddexp(0, -(design @ weights)))
        probability = base + (.05 + .9 * sigmoid) * difference
        loss = float(-np.log(probability).mean() + .5 * l2 * (weights[:-1] @ weights[:-1]))
        gradient = design.T @ (-.9 * sigmoid * (1 - sigmoid) * difference / probability) / len(samples)
        gradient[:-1] += l2 * weights[:-1]
        return loss, gradient

    weights = np.zeros(design.shape[1])
    loss, gradient = objective(weights)
    losses = [loss]
    for _ in range(epochs):
        squared = float(gradient @ gradient)
        if squared <= 1e-18:
            break
        step = 1.0
        for _ in range(30):
            candidate = weights - step * gradient
            next_loss, next_gradient = objective(candidate)
            if next_loss <= loss - 1e-4 * step * squared:
                break
            step *= .5
        else:
            raise ArithmeticError("Context gate line search failed")
        weights, loss, gradient = candidate, next_loss, next_gradient
        losses.append(loss)
    return {"kind": "adaptive", "features": list(CONTEXT_GATE_FEATURES), "mean": mean.tolist(),
            "scale": scale.tolist(), "weights": weights.tolist(), "alpha_bounds": [.05, .95],
            "epochs_budget": epochs, "epochs_completed": len(losses) - 1, "l2": l2,
            "objective": "supported-target mixture NLL + L2; no synthetic probability for unsupported words",
            "losses": losses, "fit_rows": len(samples), "shuffle_seed": shuffle_seed}


def context_gate_likelihood(rows, gate):
    groups = {}
    for name, eos in (("all", None), ("non_EOS", False), ("EOS", True)):
        labelled = [row for row in rows if row["gold"] is not None
                    and (eos is None or (row["gold"] == "EOS") == eos)]
        masses, weights = [], []
        for row in labelled:
            context = row["context"]
            alpha = context_gate_weight(context["gate_features"], gate) if context["candidate_count"] else 0.0
            masses.append((1 - alpha) * context["gold_base_mass"] + alpha * context["gold_context_mass"])
            weights.append(alpha)
        supported = [p for p in masses if p > 0]
        nll = -math.fsum(math.log(p) for p in supported) / len(supported) if supported else None
        groups[name] = {"observed_targets": len(masses), "supported": len(supported),
                        "zero_mass": len(masses) - len(supported),
                        "out_of_vocabulary": sum(not row["gold_in_train_vocabulary"] for row in labelled),
                        "in_vocabulary_zero_mass": sum(p == 0 and row["gold_in_train_vocabulary"] for p, row in zip(masses, labelled)),
                        "conditional_supported_nll": nll,
                        "full_nll": nll if len(supported) == len(masses) else None,
                        "full_nll_is_infinite": len(supported) < len(masses), "alpha": distribution(weights)}
    return groups


def run_context_tuning_probe(model, fit_documents, calibration_documents, documents):
    groups = {"bank": model.training_documents, "fit": fit_documents,
              "calibration": calibration_documents, "dev": documents}
    if any(not group for group in groups.values()):
        raise ValueError("Context tuning requires nonempty bank, fit, calibration and dev documents")
    signatures = {name: {tuple(t.text for t in doc) for doc in group} for name, group in groups.items()}
    overlaps = {f"{left}:{right}": len(signatures[left] & signatures[right])
                for i, left in enumerate(groups) for right in list(groups)[i + 1:]}
    if any(overlaps.values()):
        raise ValueError(f"Exact surface document overlap between context tuning splits: {overlaps}")
    common = dict(detailed=False, lambda_val=0., use_depletion_bonus=False, context_policy="uniform")
    baseline = {"kind": "constant", "alpha": .5}
    fit = observe(model, fit_documents, "teacher_forcing", context_gate=baseline, **common)
    calibration = observe(model, calibration_documents, "teacher_forcing", context_gate=baseline, **common)
    adaptive = fit_context_gate(fit["rows"])
    shuffled = fit_context_gate(fit["rows"], shuffle_seed=1)
    candidates = {f"constant_{alpha:g}": {"kind": "constant", "alpha": alpha}
                  for alpha in (.5, .25, .75, .05, .95)}
    candidates["adaptive"] = adaptive
    validation = {name: context_gate_likelihood(calibration["rows"], gate) for name, gate in candidates.items()}
    if any(value["all"]["conditional_supported_nll"] is None for value in validation.values()):
        raise ValueError("Context tuning calibration has no supported targets")
    best_constant = min(list(candidates)[:-1], key=lambda name: validation[name]["all"]["conditional_supported_nll"])
    selected = min(candidates, key=lambda name: validation[name]["all"]["conditional_supported_nll"])
    gates = {"fixed_half": baseline, "best_constant": candidates[best_constant],
             "adaptive": adaptive, "shuffled_features": shuffled}
    runs = {name: observe(model, documents, "teacher_forcing", context_gate=gate, **common)
            for name, gate in gates.items()}
    paired = {name: paired_word_comparison(runs["fixed_half"], run, documents)
              for name, run in runs.items() if name != "fixed_half"}
    likelihood = {name: context_gate_likelihood(run["rows"], gates[name]) for name, run in runs.items()}
    reference_rows = {(row["document"], row["position"]): row for row in runs["fixed_half"]["rows"]}
    trajectories = {}
    for name, run in runs.items():
        candidate_rows = {(row["document"], row["position"]): row for row in run["rows"]}
        shared = reference_rows.keys() & candidate_rows.keys()
        trajectories[name] = {"shared_positions": len(shared),
            "different_shared_states": sum(reference_rows[k]["causal_state_sha256"] != candidate_rows[k]["causal_state_sha256"] for k in shared),
            "changed_words": sum(reference_rows[k]["prediction"] != candidate_rows[k]["prediction"] for k in shared),
            "baseline_only_positions": len(reference_rows.keys() - candidate_rows.keys()),
            "candidate_only_positions": len(candidate_rows.keys() - reference_rows.keys())}
    autonomous = {}
    selected_control = "adaptive" if selected == "adaptive" else "best_constant"
    for name in dict.fromkeys(("fixed_half", selected_control)):
        decoder = ObservedDecoder(model, [], context_gate=gates[name], **common)
        generation = decoder.run(None, "autonomous", state=ObservedState(model), max_steps=128,
                                 oracle_boundary=False, oracle_concept=False, trace=False)
        for row in decoder.rows:
            row["gold"] = row["gold_upos"] = None
            row["context"]["gold_base_mass"] = row["context"]["gold_context_mass"] = None
        autonomous[name] = {"generation": generation, "rows": decoder.rows,
                            "copying": copying_metrics(generation["predictions"], model.training_documents)}
    report = {"diagnostic_version": "2.0.7-context-tuning", "fit": fit, "calibration": calibration,
              "gates": gates, "calibration_candidates": validation,
              "selection": {"selected": selected, "selected_control": selected_control,
                            "best_constant": best_constant, "before_dev": True},
              "runs": runs, "paired_vs_fixed_half": paired, "likelihood": likelihood,
              "trajectory_comparison": trajectories, "autonomous": autonomous,
              "stopping": {name: terminal_probe_metrics(run, documents) for name, run in runs.items()},
              "protocol": {"test_evaluated": False, "primary_SNN_changed": False, "not_acceptance": True,
                  "training": "local mixture gate only; checkpoint bank, lexicon, automaton and core frozen",
                  "split_document_counts": {name: len(group) for name, group in groups.items()},
                  "exact_surface_document_overlaps": overlaps,
                  "features": list(CONTEXT_GATE_FEATURES), "forbidden_features": ["gold", "future", "length", "position"],
                  "feature_labels": "gold masses are fitting/evaluation targets only; never gate inputs",
                  "objective": "mean supported-target mixture NLL on observed positions; zero-mass words counted, full observed NLL infinite, no floor or OOV redistribution",
                  "likelihood_scope": "observed positions only; missing suffixes remain in full_prediction_accuracy denominator and missing_predictions, not invented likelihoods",
                  "selection": "train calibration only; fixed grid [.5,.25,.75,.05,.95] plus adaptive, ties favor insertion order",
                  "alpha": "[.05,.95] when context exists; otherwise 0 exactly, original E/S fallback",
                  "metadata": "independent; no joint feedback tuning", "EOS": "original scoring and eligibility unchanged; word mixture can change EOS mass",
                  "TF": "teacher consumed words, predicted metadata, oracle surface boundary; fit/calibration frozen-half trajectory; dev actual per-gate trajectories",
                  "autonomous": "empty prompt, actual generation, 128-step budget, no oracle and no terminal-head intervention; copying is not quality",
                  "statistics": "paired document bootstrap, posthoc secondary controls, no multiplicity correction or superiority claim",
                  "limitations": "fixed vocabulary/candidate support; local gate cannot generate absent words or guarantee composition/completion"}}
    print(json.dumps({"context_tuning_selection": report["selection"],
                      "accuracy": {name: run["summary"]["full_prediction_accuracy"] for name, run in runs.items()},
                      "paired": paired, "likelihood": likelihood,
                      "autonomous": {name: {"termination": run["generation"]["termination"], "steps": run["generation"]["steps"],
                                             "copying": run["copying"]} for name, run in autonomous.items()}}), flush=True)
    return report


def validate_readout_splits(model, fit_documents, calibration_documents, documents=None):
    groups = {"bank": model.training_documents, "fit": fit_documents, "calibration": calibration_documents}
    if documents is not None:
        groups["dev"] = documents
    if any(not group or any(not doc for doc in group) for group in groups.values()):
        raise ValueError("Word readout requires nonempty document splits")
    signatures = {name: {tuple(t.text for t in doc) for doc in group} for name, group in groups.items()}
    overlaps = {f"{left}:{right}": len(signatures[left] & signatures[right])
                for i, left in enumerate(groups) for right in list(groups)[i + 1:]}
    if any(overlaps.values()):
        raise ValueError(f"Exact surface document overlap between readout splits: {overlaps}")
    return {"split_document_counts": {name: len(group) for name, group in groups.items()},
            "exact_surface_document_overlaps": overlaps}


def prepare_word_readout(model, fit_documents, calibration_documents):
    splits = validate_readout_splits(model, fit_documents, calibration_documents)
    fit = collect_word_readout_rows(model, fit_documents)
    calibration = collect_word_readout_rows(model, calibration_documents)
    words = model.memory.vocabulary[0]
    heads = {"frequency": fit_word_readout(fit, words, kind="frequency"),
             "linear": fit_word_readout(fit, words),
             "shuffled": fit_word_readout(fit, words, shuffle_seed=1)}
    baseline = word_readout_likelihood(calibration)
    if not baseline["all"]["in_vocabulary"]:
        raise ValueError("Readout calibration has no in-vocabulary targets")
    grid = (0., .05, .25, .5, .75, .95, 1.)
    candidates = {name: {f"{weight:g}": word_readout_likelihood(calibration, head, weight)
                         for weight in grid} for name, head in heads.items()}

    def nll(result):
        value = result["all"]["in_vocabulary_nll"]
        return value if value is not None else math.inf

    weights = {name: min(grid, key=lambda weight: nll(scores[f"{weight:g}"]))
               for name, scores in candidates.items()}
    scores = {"consumed_only": nll(baseline), **{name: nll(candidates[name][f"{weights[name]:g}"])
                                               for name in ("frequency", "linear")}}
    selected = min(scores, key=scores.get)
    return {"fit_rows": fit, "calibration_rows": calibration, "heads": heads,
            "calibration_candidates": candidates, "calibration_no_head": baseline,
            "selection": {"selected": selected, "weights": weights, "before_dev": True,
                          "mixture_grid": list(grid), "objective": "all IV targets NLL; fixed denominator including EOS",
                          "negative_control_excluded_from_selection": True}, "splits": splits}


def run_word_readout_probe(model, fit_documents, calibration_documents, documents):
    splits = validate_readout_splits(model, fit_documents, calibration_documents, documents)
    prepared = prepare_word_readout(model, fit_documents, calibration_documents)
    common = dict(detailed=False, lambda_val=0., use_depletion_bonus=False,
                  context_policy="uniform", capture_readout=True)
    options = {"legacy": {}, "consumed_only": {"state_policy": "consumed_word"}}
    for name, head in prepared["heads"].items():
        options[name] = {"state_policy": "consumed_word", "word_readout": head,
                         "readout_weight": prepared["selection"]["weights"][name]}
    runs = {name: observe(model, documents, "teacher_forcing", **common, **settings)
            for name, settings in options.items()}
    dev_replay = collect_word_readout_rows(model, documents)
    replay = {(row["document"], row["position"]): row for row in dev_replay}
    trajectories = {}
    for name, run in runs.items():
        differences = sum(row["causal_state_sha256"] != replay[row["document"], row["position"]]["causal_state_sha256"]
                          for row in run["rows"])
        trajectories[name] = {"shared_positions": len(run["rows"]), "different_shared_states": differences,
                              "missing_replay_positions": len(dev_replay) - len(run["rows"])}
        if name != "legacy":
            if differences:
                raise AssertionError("Word readout changed the consumed-word TF state trajectory")
            for row in run["rows"]:
                expected = replay[row["document"], row["position"]]
                if (row["previous_node"] != expected["previous_node"]
                        or row["word_readout"]["gold_retrieval_mass"] != expected["word_readout"]["gold_retrieval_mass"]):
                    raise AssertionError("Complete replay differs from actual TF retrieval routing")
    likelihood = {"consumed_only": word_readout_likelihood(dev_replay)}
    for name, head in prepared["heads"].items():
        likelihood[name] = word_readout_likelihood(dev_replay, head, prepared["selection"]["weights"][name])
    autonomous = {}
    for name, settings in options.items():
        decoder = ObservedDecoder(model, [], **common, **settings)
        state = ConsumedWordState(model) if settings.get("state_policy") == "consumed_word" else ObservedState(model)
        generation = decoder.run(None, "autonomous", state=state, max_steps=128,
                                 oracle_boundary=False, oracle_concept=False, trace=False)
        generation["gold"] = []
        for row in decoder.rows:
            for field in list(row):
                if field == "gold" or field.startswith("gold_"):
                    row[field] = None
            row["context"]["oracle_support"] = False
            row["word_readout"]["gold_retrieval_mass"] = row["word_readout"]["gold_readout_mass"] = None
        autonomous[name] = {"generation": generation, "rows": decoder.rows,
                            "copying": copying_metrics(generation["predictions"], model.training_documents)}
    report = {"diagnostic_version": "2.0.8-word-readout", **prepared, "runs": runs,
              "dev_replay_rows": dev_replay, "likelihood": likelihood, "trajectory_comparison": trajectories,
              "paired_vs_legacy": {name: paired_word_comparison(runs["legacy"], run, documents)
                                   for name, run in runs.items() if name != "legacy"},
              "paired_ordinary_vs_consumed": {name: paired_word_comparison(runs["consumed_only"], runs[name], documents, exclude_eos=True)
                                             for name in prepared["heads"]},
              "paired_ordinary_linear_vs_controls": {name: paired_word_comparison(runs[name], runs["linear"], documents, exclude_eos=True)
                                                     for name in ("frequency", "shuffled")},
              "autonomous": autonomous,
              "stopping": {name: terminal_probe_metrics(run, documents) for name, run in runs.items()},
              "protocol": {**splits, "test_evaluated": False, "primary_SNN_changed": False, "not_acceptance": True,
                  "training": "local full-bank-vocabulary softmax W,b only; frozen checkpoint, bank keys, lexicon, core and automaton",
                  "features": "copied preprediction h256 + key128; no current word, annotations, future, length or position",
                  "state_policy": "consumed surface -> train bank lexical token, otherwise surface-only X; concept lexical, event role predicted by frozen automaton after prepare_next",
                  "TF": "teacher surfaces with original oracle surface boundaries; state features independent of chosen word; actual decoder may stop with no_candidates",
                  "likelihood_scope": "complete consumed-word teacher replay including suffix after no_candidates; all candidates scored on same IV targets, no varying supported-only selection",
                  "prior": "fit target counts plus .5 per bank word; declared frequency prior, not a likelihood floor; OOV not relabeled or assigned mass",
                  "numerics": "float64 mixture in scoring and likelihood; softmax underflow counted as zero support, no probability floor",
                  "selection": "train calibration, identical predeclared weight grid for linear/frequency/shuffled; ties favor lower weight then consumed_only/frequency/linear; shuffled is negative control only",
                  "fit_unseen_words": [word for word, count in zip(prepared["heads"]["linear"]["words"], prepared["heads"]["linear"]["target_counts"]) if not count],
                  "EOS": "original penalties, eligibility, auxiliary votes and length/loop guards unchanged; no terminal head",
                  "autonomous": "empty prompt, 128 actual steps budget, no oracle; raw output and copying are not language quality",
                  "statistics": "paired document bootstrap 10000 seed1; exploratory contrasts, no multiplicity correction",
                  "limitations": "OOV unaddressed; bank still gold-past keys, not causal reindexing; canonical lexicon loses ambiguity; reused fit/calibration, no superiority claim"}}
    print(json.dumps({"word_readout_selection": report["selection"],
                      "accuracy": {name: run["summary"]["full_prediction_accuracy"] for name, run in runs.items()},
                      "ordinary": {name: run["summary"]["word_hits_by_target"]["non_EOS"] for name, run in runs.items()},
                      "likelihood": likelihood, "paired_ordinary_vs_consumed": report["paired_ordinary_vs_consumed"],
                      "paired_ordinary_linear_vs_controls": report["paired_ordinary_linear_vs_controls"],
                      "autonomous": {name: {"termination": run["generation"]["termination"],
                                             "steps": run["generation"]["steps"], "copying": run["copying"]}
                                     for name, run in autonomous.items()}}), flush=True)
    return report


def run_causal_key_probe(model, documents, readout, weight, *, shuffled_readout=None):
    if readout.get("kind") != "linear":
        raise ValueError("Causal key probe requires a fitted linear readout")
    WordReadoutMemory(model.memory, readout, weight)
    views = {"original": model, "causal": causal_key_model(model)}
    frozen = {name: view.fingerprint() for name, view in views.items()}
    bias = {"kind": "frequency", "words": readout["words"], "bias": readout["bias"]}
    heads = {"no_head": None, "linear": readout, "matched_bias": bias}
    if shuffled_readout is not None:
        WordReadoutMemory(model.memory, shuffled_readout, weight)
        heads["shuffled"] = shuffled_readout
    common = dict(detailed=False, lambda_val=0., use_depletion_bonus=False,
                  context_policy="uniform", state_policy="consumed_word", capture_readout=True)
    replays = {name: collect_word_readout_rows(view, documents) for name, view in views.items()}
    original_rows = {(row["document"], row["position"]): row for row in replays["original"]}
    for row in replays["causal"]:
        expected = original_rows[row["document"], row["position"]]
        if (row["causal_state_sha256"] != expected["causal_state_sha256"]
                or row["word_readout"]["features"] != expected["word_readout"]["features"]):
            raise AssertionError("Rekeying changed the causal teacher state")
    runs, likelihood, autonomous, agreement = {}, {}, {}, {}
    for bank, view in views.items():
        expected = {(row["document"], row["position"]): row for row in replays[bank]}
        for kind, head in heads.items():
            name = f"{bank}_{kind}"
            options = {"word_readout": head, "readout_weight": weight if head is not None else 0.}
            run = observe(view, documents, "teacher_forcing", **common, **options)
            differences = sum(row["causal_state_sha256"] != expected[row["document"], row["position"]]["causal_state_sha256"]
                              for row in run["rows"])
            for row in run["rows"]:
                replay = expected[row["document"], row["position"]]
                if (row["causal_state_sha256"] != replay["causal_state_sha256"]
                        or row["word_readout"]["features"] != replay["word_readout"]["features"]
                        or row["previous_node"] != replay["previous_node"]
                        or row["word_readout"]["gold_retrieval_mass"] != replay["word_readout"]["gold_retrieval_mass"]):
                    raise AssertionError("Actual TF differs from same-bank complete replay")
            runs[name] = run
            agreement[name] = {"shared_positions": len(run["rows"]),
                               "missing_replay_positions": len(expected) - len(run["rows"]),
                               "different_shared_states": differences}
            likelihood[name] = word_readout_likelihood(replays[bank], head, options["readout_weight"])
            decoder = ObservedDecoder(view, [], **common, **options)
            generation = decoder.run(None, "autonomous", state=ConsumedWordState(view), max_steps=128,
                                     oracle_boundary=False, oracle_concept=False, trace=False)
            generation["gold"] = []
            for row in decoder.rows:
                for field in list(row):
                    if field == "gold" or field.startswith("gold_"):
                        row[field] = None
                row["context"]["oracle_support"] = False
                row["word_readout"]["gold_retrieval_mass"] = row["word_readout"]["gold_readout_mass"] = None
            autonomous[name] = {"generation": generation, "rows": decoder.rows,
                                "word_counts": dict(Counter(fields[0] for fields in generation["predictions"])),
                                "copying": copying_metrics(generation["predictions"], model.training_documents)}
    if any(view.fingerprint() != frozen[name] for name, view in views.items()):
        raise AssertionError("Causal key probe mutated a frozen model")
    return {"diagnostic_version": "2.0.9-causal-key-probe", "runs": runs, "likelihood": likelihood,
            "replay_rows": replays, "trajectory_agreement": agreement, "autonomous": autonomous,
            "readout_feature_report": word_readout_feature_report(replays["original"], readout),
            "geometry": key_geometry_probe(model.memory, views["causal"].memory, replays["original"]),
            "bank": views["causal"].memory.report,
            "paired_geometry": {kind: paired_word_comparison(runs[f"original_{kind}"], runs[f"causal_{kind}"],
                                                            documents, exclude_eos=True) for kind in heads},
            "paired_features": {bank: paired_word_comparison(runs[f"{bank}_matched_bias"], runs[f"{bank}_linear"],
                                                             documents, exclude_eos=True) for bank in views},
            "stopping": {name: terminal_probe_metrics(run, documents) for name, run in runs.items()},
            "protocol": {"primary_SNN_changed": False, "test_evaluated": False, "not_acceptance": True,
                "weight": weight, "readout": "supplied frozen train-only W,b; matched_bias disables W only at the same weight",
                "keys": "pre-consumption consumed-word replay of original bank train surfaces; no retrieval or target annotations",
                "frozen": "original checkpoint/core/vectors/automaton/lexicon, records and original semantic membership/graph",
                "topology": "conditional geometry intervention, not full causal bank retraining; historical merges not revalidated",
                "state": "same consumed-word policy in all variants; pending reset occurs inside consumption, not before key capture",
                "search": "exact only; stale ANN index unavailable, diagnostic memory cannot be saved as checkpoint",
                "TF": "teacher surfaces and original HARD boundary policy; complete replay for likelihood, actual run for accuracy",
                "autonomous": "empty prompt, 128 steps, no oracle; unchanged EOS and synthetic boundary guards",
                "statistics": "paired document bootstrap 10000 seed1; exploratory diagnostics without multiplicity correction",
                "limitations": "fixed bank vocabulary, OOV unsupported; inherited semantic grouping; canonical lexicon loses ambiguity"}}


def paired_word_comparison(reference, candidate, documents, seed=1, exclude_eos=False):
    def counts(run):
        by_doc = Counter()
        for row in run["rows"]:
            by_doc[row["document"]] += int(row["prediction"] == row["gold"] and row["gold"] is not None
                                           and (not exclude_eos or row["gold"] != "EOS"))
        return np.array([by_doc[i] for i in range(len(documents))])
    difference = counts(candidate) - counts(reference)
    sizes = np.array([len(doc) + int(not exclude_eos) for doc in documents])
    rng = np.random.default_rng(seed)
    sampled = rng.integers(len(documents), size=(10000, len(documents)))
    estimates = difference[sampled].sum(axis=1) / sizes[sampled].sum(axis=1)
    return {"delta_correct": int(difference.sum()), "delta_Acc_w": float(difference.sum() / sizes.sum()),
            "paired_document_bootstrap_95": np.quantile(estimates, [.025, .975]).tolist(),
            "bootstrap_samples": 10000, "bootstrap_seed": seed,
            "documents_improved": int((difference > 0).sum()), "documents_worsened": int((difference < 0).sum())}


def run_v203(model, documents):
    from ziwago.v2_spec.experiments import SurfaceMarkov

    runs = {}
    for name, policy in (("global", None), ("context_cosine", "cosine"), ("context_uniform", "uniform"),
                         ("bigram_cosine", "bigram"), ("markov_gated", "markov")):
        start = perf_counter()
        result = observe(model, documents, "teacher_forcing", detailed=False, lambda_val=0.0,
                         use_depletion_bonus=False, context_policy=policy)
        result["instrumented_seconds"] = perf_counter() - start
        if name != "global":
            base_states = {(r["document"], r["position"]): r["causal_state_sha256"] for r in runs["global"]["rows"]}
            candidate_states = {(r["document"], r["position"]): r["causal_state_sha256"] for r in result["rows"]}
            common = base_states.keys() & candidate_states.keys()
            if not common or any(base_states[k] != candidate_states[k] for k in common):
                raise AssertionError("Word-only intervention changed the shared TF state trajectory")
            result["state_comparison"] = {"equal_shared_states": len(common),
                "baseline_only_positions": [list(k) for k in sorted(base_states.keys() - candidate_states.keys())],
                "candidate_only_positions": [list(k) for k in sorted(candidate_states.keys() - base_states.keys())],
                "scope": "exact digest of numerical state before selection; no equivalence claimed after either run terminates"}
            result["paired_vs_global"] = paired_word_comparison(runs["global"], result, documents)
        runs[name] = result
        print(json.dumps({"run": name, "accuracy": result["summary"]["full_prediction_accuracy"],
                          "hits": result["summary"]["word_hits_by_target"],
                          "paired_vs_global": result.get("paired_vs_global")}), flush=True)
    markov = SurfaceMarkov(model.config)
    markov.fit(model.training_documents)
    raw = markov.evaluate(documents, trace_limit=len(documents))
    for row in runs["markov_gated"]["rows"]:
        trace = raw["traces"][row["document"]]["steps"][row["position"]]
        if row["context"]["raw_prediction"] != trace["prediction"][0]:
            raise AssertionError("Gated frequency control differs from SurfaceMarkov before EOS scoring")
    autonomous = {}
    for name, policy in (("global", None), ("context_cosine", "cosine"), ("context_uniform", "uniform")):
        decoder = ObservedDecoder(model, [], detailed=False, lambda_val=0.0, use_depletion_bonus=False,
                                  context_policy=policy)
        generated = decoder.run(None, "autonomous", oracle_boundary=False, oracle_concept=False,
                                max_steps=32, state=ObservedState(model), trace=False)
        autonomous[name] = {key: generated[key] for key in ("predictions", "termination", "steps", "counters")}
        autonomous[name]["consumed_contexts"] = [row.get("context", {}).get("history", []) for row in decoder.rows]
    return {"diagnostic_version": "2.0.3", "runs": runs, "surface_markov_ungated": raw,
            "autonomous_empty_context": autonomous,
            "protocol": {"training": "none for v2; frequency control fit on checkpoint train documents only",
                         "test_evaluated": False, "production_changed": False, "not_acceptance": True,
                         "context": "all train continuations of longest observed suffix, up to 3 surfaces; bigram ablation order 1",
                         "anchor": "actual consumed past word: teacher in TF, own output in autonomous; not future gold",
                         "mixture": "word distribution only, fixed 0.5 context + 0.5 original E/S; no matches => original E/S",
                         "context_cosine": "checkpoint gamma on successor keys; all matching occurrences, no hard +5 bonus",
                         "context_gamma": model.config.gamma,
                         "context_uniform": "same candidates, frequency-only ablation; tests contribution of existing key geometry",
                         "markov_gated": "exact order-3 SurfaceMarkov word distribution; original role/concept/boundary votes and EOS rules",
                         "EOS": "penalties, eligibility, boundary, depletion state, length guard unchanged in every gated run",
                         "surface_markov_ungated": "external frequency baseline; no EOS gate, separately labelled",
                         "fixed_controls": {"policies": ["cosine", "uniform", "bigram", "markov"], "mixture_weight": .5, "max_context": 3},
                         "confirmation_caveat": "slice selection alone does not establish historical independence; audit prior run selections",
                         "primary_candidate": "context_cosine",
                         "autonomous": "one empty-context trajectory per variant, no gold input or boundary oracle, 32-step budget; not a quality benchmark",
                         "statistics": "paired bootstrap over documents; no multiple-comparison correction, not SOTA acceptance",
                         "timing": "instrumented diagnostics include logging/head probes and context index build; not latency benchmark",
                         "complexity": "global exact retained, plus all context matches; not RetoMaton cluster traversal or acceleration"}}


def run_anchor_probe(model, documents):
    baseline = observe(model, documents, "teacher_forcing", detailed=False, lambda_val=0.0,
                       use_depletion_bonus=False, pointer_bonus=0.0)
    contexts = EpisodeContexts(model.memory)
    pointer = PointerMemory(model.memory, 0.0)
    samples = []
    baseline_rows = {(r["document"], r["position"]): r for r in baseline["rows"]}
    expected_positions = sum(len(doc) + 1 for doc in documents)
    for doc_id, document in enumerate(documents):
        state = State(model.vectors, model.automaton, model.config)
        history, previous_row = [], None
        predictions = baseline["documents"][doc_id]["predictions"]
        for position, token in enumerate([*document, EOS_TOKEN]):
            row = baseline_rows.get((doc_id, position))
            if row is None:
                break
            if causal_state_digest(state) != row["causal_state_sha256"]:
                raise AssertionError("Anchor probe failed to reconstruct the full baseline state")
            key = state.key()
            ids, _ = model.memory.exact_neighbors(key)
            if ids.tolist() != row["pointer"]["global_topk"]:
                raise AssertionError("Anchor probe failed to reconstruct the baseline causal query")
            pools = {f"consumed_suffix_{order}": contexts.candidates(history, order)[1] for order in (1, 2, 3)}
            pools["predicted_word_all"] = contexts.candidates([previous_row["prediction"]], 1)[1] if previous_row else ()
            pools["consumed_word_previous_topk"] = tuple(
                successor for source in (previous_row["pointer"]["global_topk"] if previous_row else ())
                if model.memory.records[source].token.text == history[-1]
                and (successor := pointer.successor(source)) is not None)
            measurements = {}
            for name, candidates in pools.items():
                uniform = contexts.probabilities(candidates, key, False) if candidates else {}
                weighted = contexts.probabilities(candidates, key, True) if candidates else {}
                measurements[name] = {
                    "candidate_ids": list(candidates), "count": len(candidates),
                    "distinct_words": len(uniform), "entropy": entropy(uniform.values()),
                    "uniform_prediction": max(uniform, key=uniform.get) if uniform else None,
                    "weighted_prediction": max(weighted, key=weighted.get) if weighted else None,
                    "oracle_support": token.text in uniform,
                    "oracle_correct_records_outside_topk": sum(model.memory.records[i].token.text == token.text
                                                               and i not in ids for i in candidates),
                }
            samples.append({"document": doc_id, "position": position, "gold": token.text,
                            "last_consumed": history[-1] if history else None, "pools": measurements})
            if row["prediction"] is None:
                break
            if token.text != "EOS":
                chosen = predictions[position]
                state.advance(token, predicted_role=chosen[1], predicted_concept=chosen[2], boundary=token.text in HARD)
                state.last_word = token.text
                history.append(token.text)
            previous_row = row
    summary = {}
    for name in samples[0]["pools"]:
        values = [row["pools"][name] for row in samples]
        summary[name] = {
            "positions": expected_positions, "observed_positions": len(samples),
            "unobserved_positions": expected_positions - len(samples),
            "covered_positions": sum(v["count"] > 0 for v in values),
            "candidates": distribution(v["count"] for v in values),
            "oracle_support_positions": sum(v["oracle_support"] for v in values),
            "oracle_correct_outside_topk_positions": sum(v["oracle_correct_records_outside_topk"] > 0 for v in values),
            "uniform_correct": sum(v["uniform_prediction"] == row["gold"] for v, row in zip(values, samples)),
            "weighted_correct": sum(v["weighted_prediction"] == row["gold"] for v, row in zip(values, samples)),
        }
    print(json.dumps({"anchor_probe": summary}), flush=True)
    return {"diagnostic_version": "2.0.3-anchor-probe", "runs": {"baseline": baseline},
            "anchor_probe": {"summary": summary, "rows": samples},
            "protocol": {"training": "none; frozen checkpoint", "test_evaluated": False,
                         "EOS": "unchanged", "lambda_val": 0.0, "use_depletion_bonus": False,
                         "context": "case-sensitive surfaces of consumed past tokens; max order 3; same train document",
                         "oracle_support": "future gold used for support measurement only, never candidate selection or voting",
                         "predictions": "pool-only raw word votes, no EOS gate; not end-to-end accuracy",
                         "query": "full causal-state digest and exact topK verified at each observed position; unobserved positions reported"}}


def binary_auc(scores, labels):
    scores, labels = np.asarray(scores), np.asarray(labels, dtype=bool)
    positives, negatives = int(labels.sum()), int((~labels).sum())
    if not positives or not negatives:
        return None
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    _, starts, counts = np.unique(sorted_scores, return_index=True, return_counts=True)
    ranks = np.empty(len(scores))
    for start, count in zip(starts, counts):
        ranks[order[start:start + count]] = start + (count + 1) / 2
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def fit_stop_threshold(values, labels):
    values, labels = np.asarray(values), np.asarray(labels, dtype=bool)
    positives, negatives = int(labels.sum()), int((~labels).sum())
    if not positives or not negatives or np.ptp(values) <= 1e-12 * max(1.0, float(np.max(np.abs(values)))):
        return None
    candidates = []
    for sign in (1, -1):
        scores = sign * values
        order = np.argsort(-scores, kind="stable")
        sorted_scores = scores[order]
        ends = np.r_[np.flatnonzero(np.diff(sorted_scores)) + 1, len(scores)]
        tp = np.cumsum(labels[order])[ends - 1]
        fp = ends - tp
        balanced = .5 * (tp / positives + 1 - fp / negatives)
        for end, true, false, score in zip(ends, tp, fp, balanced):
            candidates.append((float(score), -int(false), float(sorted_scores[end - 1]), sign, int(true)))
        candidates.append((.5, 0, float(np.nextafter(scores.max(), math.inf)), sign, 0))
    balanced, neg_fp, threshold, sign, tp = max(candidates)
    return {"sign": sign, "threshold": threshold, "train_balanced_accuracy": balanced,
            "train_tp": tp, "train_fp": -neg_fp, "train_positive": positives, "train_negative": negatives}


def stop_signal_metrics(rows, name, threshold):
    selected = [r for r in rows if r["gold"] is not None and r["dynamics"][name] is not None]
    values = np.array([r["dynamics"][name] for r in selected])
    labels = np.array([r["gold"] == "EOS" for r in selected], dtype=bool)
    sign = threshold["sign"]
    predicted = sign * values >= threshold["threshold"]
    tp, fp = int((predicted & labels).sum()), int((predicted & ~labels).sum())
    fn, tn = int((~predicted & labels).sum()), int((~predicted & ~labels).sum())
    return {"observed": len(selected), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "auc": binary_auc(sign * values, labels), "precision": tp / max(1, tp + fp),
            "recall": tp / max(1, tp + fn), "false_positive_rate": fp / max(1, fp + tn)}


def recurrence_probe(rows):
    hashes = [r["dynamics"]["recurrent_sha256"] for r in rows]
    h = np.array([r["dynamics"]["h"] for r in rows])
    key = np.array([r["dynamics"]["key"] for r in rows])
    cycles, lags = [], {}
    for period in range(1, len(rows) // 3 + 1):
        for start in range(len(rows) - 3 * period + 1):
            block = hashes[start:start + period]
            if block == hashes[start + period:start + 2 * period] == hashes[start + 2 * period:start + 3 * period]:
                cycles.append({"start_index0": start, "period": period, "verified_cycles": 3})
                break
        lags[str(period)] = {"h_l2": distribution(np.linalg.norm(h[period:] - h[:-period], axis=1)),
                             "key_l2": distribution(np.linalg.norm(key[period:] - key[:-period], axis=1))}
    return {"positions": len(rows), "exact_three_cycle_matches": cycles, "lags": lags,
            "h_norm": distribution(np.linalg.norm(h, axis=1)),
            "scope": "finite observed trajectory; no exact match does not rule out asymptotic or longer-period cycles"}


def run_dynamics_probe(model, documents):
    common = dict(detailed=False, lambda_val=0.0, use_depletion_bonus=False, capture_dynamics=True)
    train = observe(model, model.training_documents, "teacher_forcing", **common)
    train_h = np.array([r["dynamics"]["h"] for r in train["rows"]])
    center = train_h.mean(axis=0)
    _, singular, vh = np.linalg.svd(train_h - center, full_matrices=False)
    components = vh[:3].copy()
    for component in components:
        if component[np.argmax(np.abs(component))] < 0:
            component *= -1
    variance = singular ** 2
    explained = variance[:3] / variance.sum() if variance.sum() else np.zeros(len(components))
    runs, autonomous = {}, {}
    for name, policy in (("global", None), ("context_cosine", "cosine"), ("context_uniform", "uniform")):
        runs[name] = observe(model, documents, "teacher_forcing", context_policy=policy, **common)
        decoder = ObservedDecoder(model, [], context_policy=policy, **common)
        state = ObservedState(model)
        generated = decoder.run(None, "autonomous", oracle_boundary=False, oracle_concept=False,
                                max_steps=128, state=state, trace=False)
        for row in decoder.rows:
            row["gold"] = row["gold_upos"] = None
        autonomous[name] = {"generation": generated, "rows": decoder.rows,
                            "transitions": state.measurements, "recurrence": recurrence_probe(decoder.rows)}
    for group in [train, *runs.values(), *autonomous.values()]:
        for row in group["rows"]:
            row["dynamics"]["pca"] = ((np.asarray(row["dynamics"]["h"]) - center) @ components.T).tolist()
    names = ("h_raw_norm", "innovation_norm", "carry_norm", "memory_distance", "similarity_energy",
             "history_distance", "novel_record_fraction", "word_entropy")
    stopping = {}
    for name in names:
        available = [r for r in train["rows"] if r["dynamics"][name] is not None]
        threshold = fit_stop_threshold([r["dynamics"][name] for r in available], [r["gold"] == "EOS" for r in available])
        stopping[name] = {"train_threshold": threshold,
                          "train_values": distribution(r["dynamics"][name] for r in available),
                          "unavailable_reason": "missing class or numerically constant training signal (relative tolerance 1e-12)" if threshold is None else None}
        if threshold is None:
            continue
        stopping[name]["dev"] = {key: stop_signal_metrics(run["rows"], name, threshold) for key, run in runs.items()}
        stopping[name]["autonomous_shadow_crossings_index0"] = {
            key: [r["position"] for r in run["rows"] if r["dynamics"][name] is not None
                  and threshold["sign"] * r["dynamics"][name] >= threshold["threshold"]]
            for key, run in autonomous.items()}
    comparisons = {}
    for name, auto in autonomous.items():
        terminal = [r for r in runs[name]["rows"] if r["gold"] == "EOS"]
        comparison = {"tf_EOS_observed": len(terminal), "tf_EOS_block_reasons": dict(Counter(
            reason for r in terminal for reason in r["eos_block_reasons"])),
            "tf_EOS_signals": {signal: distribution(r["dynamics"][signal] for r in terminal) for signal in names}}
        if len(auto["rows"]) > 15:
            step = auto["rows"][15]
            comparison["before_token_16"] = {"prediction": step["prediction"], "eos_block_reasons": step["eos_block_reasons"],
                "signals": {signal: step["dynamics"][signal] for signal in names},
                "distance_to_tf_EOS_h": distribution(np.linalg.norm(np.asarray(r["dynamics"]["h"]) - step["dynamics"]["h"]) for r in terminal)}
        comparisons[name] = comparison
    output = {"diagnostic_version": "2.0.4-dynamics", "runs": runs, "train_dynamics": train,
              "autonomous_dynamics": autonomous, "stopping_signals": stopping, "terminal_comparison": comparisons,
              "pca": {"fit_split": "checkpoint train TF only", "mean": center.tolist(), "components": components.tolist(),
                      "explained_variance_ratio": explained.tolist(), "spike_data": False},
              "protocol": {"training": "no model training; PCA and scalar stopping thresholds fit on train only",
                  "test_evaluated": False, "production_changed": False, "not_acceptance": True,
                  "EOS": "unchanged; every proposed threshold is shadow-only, never stops generation",
                  "state": "pre-selection h/key; raw update metrics refer to the previously consumed token",
                  "cycle": "three exact complete cycles; every period <= observed length/3; full recurrent vectors, frames, structural state, consumed context and previous semantic node; excludes absolute position and telemetry counters",
                  "PCA": "descriptive projection of continuous h, not spikes; full-space lag distances reported separately",
                  "energy": "negative log-mean-exp(gamma*cosine)/gamma over the full fixed bank; not a Lyapunov or physical energy",
                  "memory": "read-only bank; repeated retrieval never removes records",
                  "thresholds": "best balanced accuracy on train, ties prefer fewer false positives; independent scalar hypotheses, not a new EOS gate",
                  "autonomous": "one deterministic empty-prompt trajectory per policy, 128 steps; no gold reference or claims of quality"}}
    print(json.dumps({"dynamics": {name: {"steps": a["generation"]["steps"], "termination": a["generation"]["termination"],
          "exact_cycles": a["recurrence"]["exact_three_cycle_matches"]} for name, a in autonomous.items()},
          "pca_variance": explained.tolist(), "stop_signal_dev_global": {name: value.get("dev", {}).get("global") for name, value in stopping.items()},
          "tf_EOS_block_reasons": comparisons["global"]["tf_EOS_block_reasons"]}), flush=True)
    return output


def terminal_features(row, include_h=True):
    dynamics = row["dynamics"]
    history = dynamics["history_distance"]
    scalars = [row["eos_E_mass"], row["eos_mixed_mass"], dynamics["word_entropy"],
               dynamics["memory_distance"], dynamics["similarity_energy"],
               0.0 if history is None else history, float(history is not None), dynamics["novel_record_fraction"]]
    return np.asarray([*(dynamics["h"] if include_h else []), *scalars], dtype=float)


def fit_terminal_readout(rows, include_h=True, epochs=300, l2=.01):
    features = np.asarray([terminal_features(row, include_h) for row in rows])
    labels = np.asarray([row["gold"] == "EOS" for row in rows], dtype=float)
    positive, negative = int(labels.sum()), int((1 - labels).sum())
    if not positive or not negative:
        raise ValueError("Terminal readout requires both training classes")
    mean, scale = features.mean(axis=0), features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    design = np.column_stack(((features - mean) / scale, np.ones(len(rows))))
    sample_weight = np.where(labels == 1, .5 / positive, .5 / negative)
    gram = design.T @ (sample_weight[:, None] * design)
    learning_rate = .9 / (.25 * float(np.linalg.eigvalsh(gram)[-1]) + l2)
    weights = np.zeros(design.shape[1])
    for _ in range(epochs):
        logits = design @ weights
        probabilities = np.exp(-np.logaddexp(0, -logits))
        gradient = design.T @ (sample_weight * (probabilities - labels))
        gradient[:-1] += l2 * weights[:-1]
        weights -= learning_rate * gradient
    logits = design @ weights
    loss = float(sample_weight @ (np.logaddexp(0, logits) - labels * logits)
                 + .5 * l2 * (weights[:-1] @ weights[:-1]))
    return {"kind": "linear", "include_h": include_h, "mean": mean.tolist(), "scale": scale.tolist(),
            "weights": weights.tolist(), "epochs": epochs, "l2": l2, "learning_rate": learning_rate,
            "initial_loss": math.log(2), "final_loss": loss, "fit_rows": len(rows), "fit_positive": positive}


def terminal_score(row, head):
    if head["kind"] == "eos_mass":
        return row["eos_E_mass"]
    features = (terminal_features(row, head["include_h"]) - np.asarray(head["mean"])) / np.asarray(head["scale"])
    weights = np.asarray(head["weights"])
    return float(features @ weights[:-1] + weights[-1])


def calibrate_terminal_gate(rows, scores, max_fpr=.01):
    scores = np.asarray(scores)
    labels = np.asarray([r["gold"] == "EOS" for r in rows], dtype=bool)
    eligible = np.asarray([r["depth"] == 0 for r in rows], dtype=bool)
    positive, negative = int(labels.sum()), int((~labels).sum())
    if not positive or not negative:
        raise ValueError("Terminal calibration requires both classes")
    candidates = [(0, 0, float(np.nextafter(scores.max(), math.inf)))]
    for threshold in np.unique(scores):
        predicted = eligible & (scores >= threshold)
        tp, fp = int((predicted & labels).sum()), int((predicted & ~labels).sum())
        if fp <= math.floor(max_fpr * negative):
            candidates.append((tp, -fp, float(threshold)))
    tp, neg_fp, threshold = max(candidates)
    return {"threshold": threshold, "max_fpr": max_fpr, "calibration_positive": positive,
            "calibration_negative": negative, "calibration_tp": tp, "calibration_fp": -neg_fp,
            "bound_scope": "added trigger only; preserved baseline EOS is not bounded"}


class SurfaceClosure:
    pairs = {"(": ")", "[": "]", "{": "}", "\"": "\"", "'": "'",
             "``": "''", "“": "”", "‘": "’", "«": "»"}

    def __init__(self):
        self.expected, self.pending = [], False
        self.unmatched_closers = 0

    def consume(self, word):
        if self.expected and word == self.expected[-1]:
            self.expected.pop()
            return
        self.pending = False
        if word in self.pairs:
            self.expected.append(self.pairs[word])
        elif word in self.pairs.values():
            self.unmatched_closers += 1

    def snapshot(self):
        return {"expected": list(self.expected), "pending": self.pending}

    def decide(self, requested, depth):
        if requested and self.expected:
            self.pending = True
        return depth == 0 and not self.expected and (requested or self.pending)


def terminal_probe_metrics(run, documents, head=None, gate=None, *, closure_guard=False):
    decisions, tp, fp, fn, tn = [], 0, 0, 0, 0
    closures, consumed = {}, {}
    for row in run["rows"]:
        score = terminal_score(row, head) if head is not None else None
        trigger = (head is not None and row["depth"] == 0 and score >= gate["threshold"])
        stop = row["prediction"] == "EOS" or trigger
        closure = None
        if closure_guard:
            doc_id, position = row["document"], row["position"]
            controller = closures.setdefault(doc_id, SurfaceClosure())
            for token in documents[doc_id][consumed.get(doc_id, 0):position]:
                controller.consume(token.text)
            consumed[doc_id] = position
            before = controller.snapshot()
            requested = bool(stop)
            stop = controller.decide(requested, row["depth"])
            closure = {"before": before, "after": controller.snapshot(), "requested": requested,
                       "vetoed": requested and not stop, "unmatched_closers": controller.unmatched_closers}
        prediction = "EOS" if stop else row["prediction"]
        if closure_guard and not stop and prediction == "EOS":
            prediction = next((word for word, _ in row.get("top3", []) if word != "EOS"), None)
        positive = row["gold"] == "EOS"
        tp += int(stop and positive)
        fp += int(stop and not positive)
        fn += int(not stop and positive)
        tn += int(not stop and not positive)
        decisions.append({"document": row["document"], "position": row["position"], "gold": row["gold"],
                          "score": score, "eligible": row["depth"] == 0, "trigger": bool(trigger),
                          "stop": bool(stop), "prediction": prediction,
                          **({"closure": closure} if closure_guard else {})})
    first_stops, correct, emitted = [], 0, 0
    for doc_id, document in enumerate(documents):
        rows = [r for r in decisions if r["document"] == doc_id]
        failure = next((r["position"] for r in rows if r["prediction"] is None), None)
        reachable = [r for r in rows if failure is None or r["position"] < failure]
        first = next((r["position"] for r in reachable if r["stop"]), None)
        prefix = [r for r in reachable if first is None or r["position"] <= first]
        correct += sum(r["prediction"] == r["gold"] for r in prefix)
        emitted += len(prefix)
        first_stops.append({"document": doc_id, "first_position": first, "gold_end_position": len(document),
                            "outcome": "no_stop" if first is None else "on_time" if first == len(document) else "early",
                            **({"first_failure_position": failure if first is None else None} if closure_guard else {})})
    expected = sum(len(document) + 1 for document in documents)
    return {"observed_confusion": {"observed": len(decisions), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "score_auc": binary_auc([r["score"] for r in decisions], [r["gold"] == "EOS" for r in decisions])
                             if head is not None else None,
                "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
                "false_positive_rate": fp / max(1, fp + tn)},
            "gold_positions": expected, "unobserved_positions": expected - len(decisions),
            "first_stop_counts": dict(Counter(r["outcome"] for r in first_stops)), "first_stops": first_stops,
            "first_stop_accuracy": {"correct": correct, "denominator": expected, "Acc_w": correct / expected,
                                    "missing_predictions": expected - emitted}, "decisions": decisions}


class TerminalDecoder(ObservedDecoder):
    def __init__(self, *args, terminal_head, terminal_gate, closure_guard=False, prefix_tokens=(), **kwargs):
        super().__init__(*args, **kwargs)
        self.terminal_head, self.terminal_gate = terminal_head, terminal_gate
        self.closure = SurfaceClosure() if closure_guard else None
        words = [token.text for token in prefix_tokens]
        self.closure_position = len(words)
        if self.closure is not None:
            for word in words:
                self.closure.consume(word)
        if words and isinstance(self.memory, ContextMemory):
            self.memory.history = words[-3:]

    def step(self, state, previous_node=None):
        if self.closure is not None:
            delta = state.absolute_pos - self.closure_position
            if delta == 1:
                self.closure.consume(state.last_word)
            elif delta != 0:
                raise ValueError("Closure control requires the actual prefix and one consumed token per step")
            self.closure_position = state.absolute_pos
            closure_before = self.closure.snapshot()
        chosen, token, info = super().step(state, previous_node)
        row = self.rows[-1]
        score = terminal_score(row, self.terminal_head)
        fired = state.p == 0 and score >= self.terminal_gate["threshold"]
        row["terminal"] = {"baseline_prediction": row["prediction"], "score": score,
                           "threshold": self.terminal_gate["threshold"], "eligible": state.p == 0, "fired": fired}
        if self.closure is not None:
            requested = fired or row["prediction"] == "EOS"
            stop = self.closure.decide(requested, state.p)
            fired = stop and (fired or closure_before["pending"])
            row["terminal"].update(fired=fired, closure={"before": closure_before,
                "after": self.closure.snapshot(), "requested": requested, "vetoed": requested and not stop,
                "unmatched_closers": self.closure.unmatched_closers})
            if "dynamics" in row:
                core_digest = row["dynamics"]["recurrent_sha256"]
                row["dynamics"]["core_recurrent_sha256"] = core_digest
                payload = {"core": core_digest, "closure": closure_before}
                row["dynamics"]["recurrent_sha256"] = hashlib.sha256(
                    json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
            if not stop and row["prediction"] == "EOS":
                word = next((w for w, value in info["scores"].items() if w != "EOS" and math.isfinite(value)), None)
                retrieval = info["retrieval"]
                if word == "BOUNDARY_CANDIDATE":
                    chosen = (word, "BOUNDARY", NONE, "BOUNDARY")
                    token = Token(word, word, "PUNCT", role="BOUNDARY")
                elif word is not None:
                    chosen, token = (word, *retrieval.prediction[1:]), retrieval.tokens[word]
                else:
                    chosen = token = None
                if self.metadata_policy != "independent":
                    row["terminal"]["vetoed_metadata"] = row.get("metadata")
                    metadata = empirical_joint_metadata(self.memory, retrieval, chosen,
                        key=self.key_function(state), previous_node=previous_node)
                    metadata.update(policy=self.metadata_policy,
                                    changed=self.metadata_policy == "joint" and metadata["proposal_changed"])
                    if metadata["changed"]:
                        proposed = metadata["proposed"]
                        chosen = (word, proposed["role"], proposed["concept"], proposed["boundary"])
                    row["metadata"] = metadata
                row["prediction"] = word
                row["selected_head"] = head_metrics(self.automaton, state, token) if token else None
        info["diagnostics"]["terminal_gate_hit"] = int(fired)
        if fired:
            chosen, token = ("EOS", "BOUNDARY", NONE, "EOS"), EOS_TOKEN
            row["prediction"] = "EOS"
            row["selected_head"] = head_metrics(self.automaton, state, token)
        return chosen, token, info


def run_terminal_probe(model, documents):
    if len(model.training_documents) < 2:
        raise ValueError("Terminal probe requires separate train fit and calibration documents")
    common = dict(detailed=False, lambda_val=0.0, use_depletion_bonus=False,
                  capture_dynamics=True, context_policy="uniform")
    split = 3 * len(model.training_documents) // 4
    training = {"clean": observe(model, model.training_documents, "teacher_forcing", **common),
                "noise": observe(model, model.training_documents, "teacher_forcing", state_noise=.15,
                                 noise_seed=101, **common)}
    fit_rows = {name: [r for r in run["rows"] if r["document"] < split] for name, run in training.items()}
    calibration = [r for r in training["clean"]["rows"] if r["document"] >= split]
    heads = {"eos_mass": {"kind": "eos_mass"},
             "clean": fit_terminal_readout(fit_rows["clean"] * 2),
             "noise": fit_terminal_readout(fit_rows["clean"] + fit_rows["noise"]),
             "retrieval_only": fit_terminal_readout(fit_rows["clean"] * 2, include_h=False)}
    gates = {name: calibrate_terminal_gate(calibration, [terminal_score(r, head) for r in calibration])
             for name, head in heads.items()}
    dev = {"clean": observe(model, documents, "teacher_forcing", **common),
           "noise": observe(model, documents, "teacher_forcing", state_noise=.15, noise_seed=10001, **common)}
    metrics = {condition: {"baseline": terminal_probe_metrics(run, documents),
                          **{name: terminal_probe_metrics(run, documents, head, gates[name])
                             for name, head in heads.items()}} for condition, run in dev.items()}
    autonomous = {}
    for name in ("baseline", *heads):
        decoder = (ObservedDecoder(model, [], **common) if name == "baseline" else
                   TerminalDecoder(model, [], terminal_head=heads[name], terminal_gate=gates[name], **common))
        state = ObservedState(model)
        generation = decoder.run(None, "autonomous", state=state, max_steps=128,
                                 oracle_boundary=False, oracle_concept=False, trace=False)
        for row in decoder.rows:
            row["gold"] = row["gold_upos"] = None
        autonomous[name] = {"generation": generation, "rows": decoder.rows, "transitions": state.measurements,
                            "recurrence": recurrence_probe(decoder.rows)}
    report = {"diagnostic_version": "2.0.5-terminal", "heads": heads, "gates": gates,
              "training": training, "runs": dev, "metrics": metrics, "autonomous": autonomous,
              "protocol": {"test_evaluated": False, "production_changed": False, "not_acceptance": True,
                  "training": "local balanced binary CE on frozen pre-selection features; no BPTT, core/bank/automaton unchanged",
                  "fit_train_index0": list(range(split)),
                  "calibration_train_index0": list(range(split, len(model.training_documents))),
                  "calibration_caveat": "held out from readout fitting, but present in original pilot memory training",
                  "calibration": "added trigger only, not baseline EOS OR trigger; clean train, maximize TP subject to <=1% empirical non-EOS FP; ties fewer FP then higher threshold; not a population guarantee",
                  "features": "h plus EOS E/mixed mass, word entropy, memory distance, similarity energy, history distance/presence and novel record fraction; no gold, length or future tokens",
                  "noise": {"sigma": .15, "train_seed": 101, "dev_seed": 10001,
                            "rule": "pre-selection nonzero h += N(0,sigma/sqrt(d)), then normalize; influences retrieval and subsequent state",
                            "mixture": "clean uses two identical copies; noise uses clean+perturbed rows; 300 full-batch updates each",
                            "scope": "noise injection, not scheduled sampling; teacher words and oracle boundaries retained; improves readout robustness if measured, not frozen-core attractor basins"},
                  "EOS": "separate diagnostic trigger overrides coverage/predicate/boundary eligibility; nonempty stack forbidden, existing valid EOS preserved; no production gate changes",
                  "teacher_forcing": "shadow scores on identical per-condition states; first-stop counterfactual includes missed suffix; does not feed EOS decisions back",
                  "autonomous": "actual EOS intervention, one empty-prompt deterministic trajectory per control, 128-step budget; no claim of semantic completion",
                  "controls": "uniform context memory, lambda_val=0 and depletion bonus off; compare baseline, calibrated raw E EOS mass, clean/noise heads, retrieval-only ablation",
                  "dev": "reserved dev[80:144], all fits and thresholds frozen before evaluation; no test evaluation"}}
    print(json.dumps({"terminal": {condition: {name: {"confusion": result["observed_confusion"],
                         "first_stops": result["first_stop_counts"], "accuracy": result["first_stop_accuracy"]}
                         for name, result in group.items()} for condition, group in metrics.items()},
                      "autonomous": {name: {"steps": a["generation"]["steps"], "termination": a["generation"]["termination"]}
                                     for name, a in autonomous.items()}, "gates": gates}), flush=True)
    return report


def copying_metrics(predictions, training_documents):
    positions = defaultdict(list)
    for doc_id, document in enumerate(training_documents):
        for position, token in enumerate(document):
            positions[token.text].append((doc_id, position))
    words = [prediction[0] for prediction in predictions if prediction[0] != "EOS"]
    previous, longest = {}, 0
    for word in words:
        current = {(doc_id, position): previous.get((doc_id, position - 1), 0) + 1
                   for doc_id, position in positions.get(word, ())}
        longest = max(longest, max(current.values(), default=0))
        previous = current
    return {"generated_non_EOS": len(words), "longest_contiguous_train_span": longest,
            "longest_span_fraction": longest / max(1, len(words)),
            "exact_train_document_matches": [i for i, doc in enumerate(training_documents)
                                             if words == [token.text for token in doc]]}


def run_consistency_probe(model, documents):
    if len(model.training_documents) < 2:
        raise ValueError("Consistency probe requires separate train fit and calibration documents")
    common = dict(detailed=False, lambda_val=0., use_depletion_bonus=False,
                  capture_dynamics=True, context_policy="uniform")
    training = observe(model, model.training_documents, "teacher_forcing", **common)
    split = 3 * len(model.training_documents) // 4
    fit_rows = [row for row in training["rows"] if row["document"] < split]
    calibration = [row for row in training["rows"] if row["document"] >= split]
    head = fit_terminal_readout(fit_rows * 2, include_h=False)
    gate = calibrate_terminal_gate(calibration, [terminal_score(row, head) for row in calibration])
    runs, metrics = {}, {}
    for name, policy in (("independent", "shadow"), ("joint", "joint")):
        runs[name] = observe(model, documents, "teacher_forcing", metadata_policy=policy, **common)
        metrics[name] = {"baseline": terminal_probe_metrics(runs[name], documents),
                        "terminal": terminal_probe_metrics(runs[name], documents, head, gate),
                        "close_terminal": terminal_probe_metrics(runs[name], documents, head, gate, closure_guard=True)}
    paired = paired_word_comparison(runs["independent"], runs["joint"], documents)
    prompts = [("empty", []), ("round_open", [Token("(", "(", "PUNCT")]),
               ("quote_open", [Token('"', '"', "PUNCT")])]
    prompts.extend((f"dev_prefix_{i}", [Token(t.text, t.lemma, t.upos, xpos=t.xpos) for t in doc[:3]])
                   for i, doc in enumerate(documents[:4]))
    autonomous = {}
    for prompt_name, prefix in prompts:
        autonomous[prompt_name] = {}
        for policy in ("shadow", "joint"):
            for guarded in (False, True):
                name = ("independent" if policy == "shadow" else policy) + ("_closed" if guarded else "_terminal")
                state = ObservedState(model)
                for token in prefix:
                    state.advance(token, predicted_concept=model.vocabulary.concept(token))
                    state.last_word = token.text
                decoder = TerminalDecoder(model, [], terminal_head=head, terminal_gate=gate,
                    closure_guard=guarded, prefix_tokens=prefix, metadata_policy=policy, **common)
                generation = decoder.run(None, "autonomous", state=state, max_steps=128,
                    oracle_boundary=False, oracle_concept=False, trace=False)
                for row in decoder.rows:
                    row["gold"] = row["gold_upos"] = None
                autonomous[prompt_name][name] = {"prefix": [token.text for token in prefix],
                    "generation": generation, "rows": decoder.rows, "transitions": state.measurements,
                    "recurrence": recurrence_probe(decoder.rows),
                    "copying": copying_metrics(generation["predictions"], model.training_documents)}
    report = {"diagnostic_version": "2.0.6-consistency", "head": head, "gate": gate,
              "training": training, "runs": runs, "metrics": metrics, "paired_joint_vs_independent": paired,
              "autonomous": autonomous,
              "protocol": {"test_evaluated": False, "primary_SNN_changed": False, "not_acceptance": True,
                  "training": "frozen core/memory; same retrieval-only readout as v2.0.5, fit and calibration train-only before dev",
                  "fit_train_index0": list(range(split)),
                  "calibration_train_index0": list(range(split, len(model.training_documents))),
                  "calibration_caveat": "calibration documents already in pilot bank; joint-feedback distribution shift not recalibrated",
                  "dev": "reserved dev[144:208]; previous dev[0:144] exploratory/regression only",
                  "metadata": "empirical selected-word joint r/c/b across contributing E/S/context records; shadow vs actual feedback; not a Laplace-smoothed joint model",
                  "boundary": "postselection boundary metadata does not change surface-derived state boundary or original EOS eligibility",
                  "closure": "causal delimiter stack; veto EOS while open; carry requested stop only through matching closers; any other token cancels pending stop; syntax stack still forbids EOS",
                  "delimiter_policy": "() [] {} symmetric standalone quotes/apostrophes, paired backticks and typographic quotes; embedded apostrophes ignored; mismatches do not pop; unmatched symmetric quote opens a span, no future guessing",
                  "closure_caveat": "known-open spans only; unmatched/unclosed constructs may hit budget; never invent closers; no guarantee of semantic completion",
                  "TF": "per-position shadow confusion is separate from reachable first-stop counts; no_candidates truncates the counterfactual, full gold suffix stays in denominator; metadata feedback changes states and later words",
                  "autonomous": "actual interventions, 128 steps; fixed empty/open-delimiter prompts plus first 3 cached lexical tokens from first 4 dev docs, gold role/head/deprel stripped; continuation only copying metric",
                  "controls": "uniform context, lambda_val=0, depletion bonus off; independent vs joint crossed with terminal vs close-terminal; all thresholds frozen"}}
    print(json.dumps({"consistency": {name: {control: {"first_stops": value["first_stop_counts"],
        "confusion": value["observed_confusion"], "accuracy": value["first_stop_accuracy"]}
        for control, value in group.items()} for name, group in metrics.items()},
        "paired_joint_vs_independent": paired,
        "autonomous": {prompt: {name: {"termination": value["generation"]["termination"],
            "steps": value["generation"]["steps"], "copying": value["copying"]}
            for name, value in group.items()} for prompt, group in autonomous.items()}}), flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dev-count", type=int, default=16)
    parser.add_argument("--dev-offset", type=int, default=0)
    parser.add_argument("--auto-count", type=int, default=4)
    parser.add_argument("--experiment", choices=("collapse", "v2.0.1", "v2.0.2", "v2.0.3-probe", "v2.0.3", "v2.0.4-dynamics", "v2.0.5-terminal", "v2.0.6-consistency", "v2.0.7-context-tuning", "v2.0.8-word-readout"), default="collapse")
    parser.add_argument("--concept-log-docs", type=int, default=10)
    parser.add_argument("--pointer-probes", type=int, default=100)
    parser.add_argument("--pointer-bonus", type=float, default=5.0)
    args = parser.parse_args(argv)
    terminal_experiment = args.experiment == "v2.0.5-terminal"
    consistency_experiment = args.experiment == "v2.0.6-consistency"
    tuning_experiment = args.experiment == "v2.0.7-context-tuning"
    readout_experiment = args.experiment == "v2.0.8-word-readout"
    max_dev = 64 if terminal_experiment or consistency_experiment or tuning_experiment or readout_experiment or (args.experiment == "v2.0.3" and args.dev_offset == 16) else 16
    if not 1 <= args.dev_count <= max_dev:
        parser.error(f"Require 1 <= dev-count <= {max_dev}")
    if readout_experiment:
        if args.dev_offset != 272:
            parser.error("v2.0.8-word-readout requires dev-offset=272 for reserved confirmation data")
    elif tuning_experiment:
        if args.dev_offset != 208:
            parser.error("v2.0.7-context-tuning requires dev-offset=208 for reserved confirmation data")
    elif consistency_experiment:
        if args.dev_offset != 144:
            parser.error("v2.0.6-consistency requires dev-offset=144 for reserved confirmation data")
    elif terminal_experiment:
        if args.dev_offset != 80:
            parser.error("v2.0.5-terminal requires dev-offset=80 for reserved confirmation data")
    elif args.dev_offset not in (0, 16) or (args.dev_offset and args.experiment != "v2.0.3"):
        parser.error("dev-offset=16 is reserved for the v2.0.3 confirmation slice")
    if args.experiment == "collapse" and not 1 <= args.auto_count <= args.dev_count:
        parser.error("Require 1 <= auto-count <= dev-count")
    if args.experiment == "v2.0.1" and not 1 <= args.concept_log_docs <= args.dev_count:
        parser.error("Require 1 <= concept-log-docs <= dev-count")
    if args.experiment == "v2.0.2" and (not 1 <= args.pointer_probes <= 100
            or not math.isfinite(args.pointer_bonus) or args.pointer_bonus < 0):
        parser.error("Require 1 <= pointer-probes <= 100 and finite nonnegative pointer-bonus")
    if not in_capped_job():
        parser.error("Run under tools/limited_run.py --ram-pct 55 --cpu-pct 50")
    output = PureWindowsPath(str(args.output))
    if output.drive.lower() != "d:" or not output.is_absolute() or not args.output.parent.is_dir():
        parser.error("Use a new JSON file in an existing absolute D: directory")
    if args.output.suffix.lower() != ".json" or args.output.exists():
        parser.error("Output must be a new .json artifact")
    started = perf_counter()
    source_paths = [Path(__file__), *sorted((ROOT / "ziwago/v2_spec").rglob("*.py")),
                    *sorted((ROOT / "ziwago/v2_spec/assets").glob("*"))]
    hashes_before = {str(p): digest(p) for p in source_paths if p.is_file()}
    checkpoint_hash = digest(args.checkpoint)
    model = FrontierModel.load(args.checkpoint)
    frozen = model.fingerprint()
    if model.retrieval_only or model.key_function.__name__ != "_state_key":
        parser.error("This diagnostic requires the full v2 model")
    bank_count = len(model.training_documents)
    if (tuning_experiment or readout_experiment) and bank_count != 128:
        parser.error(f"{args.experiment} requires the frozen train128 pilot")
    docs, provenance = load_cached_corpus(train_count=256 if tuning_experiment or readout_experiment else bank_count,
                                          dev_count=args.dev_offset + args.dev_count, test_count=1)
    docs["dev"] = docs["dev"][args.dev_offset:]
    provenance["evaluated_dev_index0"] = list(range(args.dev_offset, args.dev_offset + args.dev_count))
    provenance["evaluated_dev_selected"] = provenance["selected"]["dev"][args.dev_offset:]
    if docs["train"][:bank_count] != model.training_documents:
        raise ValueError("Checkpoint train documents differ from pinned corpus")
    report = {"status": "running", "checkpoint": str(args.checkpoint), "checkpoint_sha256": checkpoint_hash,
              "model_fingerprint": frozen, "corpus": provenance, "config": model.config.report(),
              "protocol": {"training": "none; frozen saved weights", "test_evaluated": False,
                           "train_reconstruction": "all checkpoint train records; oracle past roles/concepts/boundaries",
                           "dev": "diagnostic data, not acceptance", "oracle_boundary": True, "noise": 0,
                           "same_context_controls": "rescore identical retrieval and state; not retraining or promotion",
                           "no_eos_penalties": "zero beta_eos/beta_state, preserve eligibility/stack/length guard and beta_len",
                           "no_eos_control": "remove EOS energy AND eligibility AND synthetic length guard; nested-stack exclusion retained",
                           "lexical_concept_control": "concept of consumed token, no future labels; TF uses teacher word, autonomous uses own word",
                           "observation_state": "weights/numerical state unchanged; query telemetry counters are incremented",
                           "query_controls": "zero one query component against unchanged memory, every fourth position",
                           "gold_state_replay": "oracle past role/concept/boundary, not valid autonomous inference",
                           "autonomous": "first dev documents, aligned prefix diagnostics; no overall accuracy claim",
                           "router": "lambda_r on pointer, zero on global; not vectors.alpha",
                           "ssm": "h is normalized; h_raw_norm is measured before normalization",
                           "head_pi_gold_role": "meaningful only for annotated gold tokens, not generated lexical defaults"},
              "index": {"checkpoint_effective_backend": model.memory.effective_backend,
                        "diagnostic_backend": "exact", "configured_k": model.memory.config.k_mem,
                        "validation": {k: v for k, v in model.memory.report["validation"].items() if k != "hits"}},
              "lambda_spectrum": distribution(model.vectors.lambdas), "runs": {}}
    if args.experiment == "v2.0.1":
        report.update(run_v201(model, docs["dev"], args.concept_log_docs))
    elif args.experiment == "v2.0.2":
        report.update(run_v202(model, docs["dev"], args.pointer_probes, args.pointer_bonus))
    elif tuning_experiment or readout_experiment:
        runner = run_word_readout_probe if readout_experiment else run_context_tuning_probe
        report.update(runner(model, docs["train"][128:192], docs["train"][192:256], docs["dev"]))
        report["protocol"].update(fit_train_index0=list(range(128, 192)),
                                  calibration_train_index0=list(range(192, 256)),
                                  bank_train_index0=list(range(128)), dev_index0=provenance["evaluated_dev_index0"])
    elif consistency_experiment:
        report.update(run_consistency_probe(model, docs["dev"]))
        report["protocol"]["dev_index0"] = provenance["evaluated_dev_index0"]
    elif terminal_experiment:
        report.update(run_terminal_probe(model, docs["dev"]))
        report["protocol"]["dev_index0"] = provenance["evaluated_dev_index0"]
    elif args.experiment == "v2.0.4-dynamics":
        report.update(run_dynamics_probe(model, docs["dev"]))
    elif args.experiment == "v2.0.3-probe":
        report.update(run_anchor_probe(model, docs["dev"]))
    elif args.experiment == "v2.0.3":
        report.update(run_v203(model, docs["dev"]))
        report["protocol"]["dev"] = "confirmation; controls fixed before evaluation" if args.dev_offset else "exploratory diagnostic"
        report["protocol"]["dev_index0"] = provenance["evaluated_dev_index0"]
    else:
        runs = [
            ("train_gold_state", model.training_documents, "teacher_forcing", "full", True, False),
            ("dev_gold_state", docs["dev"], "teacher_forcing", "full", True, True),
            ("dev_teacher_forcing", docs["dev"], "teacher_forcing", "full", False, True),
            ("dev_autonomous", docs["dev"][:args.auto_count], "autonomous", "full", False, True),
            ("dev_TF_no_auto", docs["dev"], "teacher_forcing", "no_auto", False, False),
            ("dev_TF_no_depletion", docs["dev"], "teacher_forcing", "no_depletion", False, False),
            ("dev_TF_no_auto_no_depletion", docs["dev"], "teacher_forcing", "no_auto_no_depletion", False, False),
            ("dev_auto_no_auto", docs["dev"][:args.auto_count], "autonomous", "no_auto", False, False),
            ("dev_auto_no_auto_no_depletion", docs["dev"][:args.auto_count], "autonomous", "no_auto_no_depletion", False, False),
        ]
        for name, documents, mode, scoring, replay, detailed in runs:
            result = observe(model, documents, mode, scoring, replay, detailed)
            report["runs"][name] = result
            print(json.dumps({"run": name, "steps": result["summary"]["steps"],
                              "observed_prefix_accuracy": result["summary"]["observed_prefix_accuracy"], "routes": result["summary"]["routes"]}), flush=True)
        extra_runs = [
            ("dev_TF_lexical_concept", docs["dev"], "teacher_forcing", True, True),
            ("dev_free_autonomous", docs["dev"][:args.auto_count], "autonomous", False, False),
            ("dev_free_auto_lexical_concept", docs["dev"][:args.auto_count], "autonomous", True, False),
        ]
        for name, documents, mode, lexical, boundary in extra_runs:
            result = observe(model, documents, mode, use_oracle_concept=lexical, oracle_boundary=boundary)
            report["runs"][name] = result
            print(json.dumps({"run": name, "accuracy": result["summary"]["full_prediction_accuracy"],
                              "events": result["summary"]["transitions"]["events"]}), flush=True)
    hashes_after = {str(p): digest(p) for p in source_paths if p.is_file()}
    report["integrity"] = {"frozen": model.fingerprint() == frozen, "sources_unchanged": hashes_before == hashes_after,
                           "checkpoint_unchanged": digest(args.checkpoint) == checkpoint_hash,
                           "cache_unchanged": digest(CACHE) == provenance["cache_sha256"],
                           "source_sha256": hashes_after}
    if not all(report["integrity"][key] for key in ("frozen", "sources_unchanged", "checkpoint_unchanged", "cache_unchanged")):
        raise AssertionError("Diagnostic mutated a protected input")
    report.update(status="complete", elapsed_seconds=perf_counter() - started)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False)
    print(json.dumps({"status": "complete", "output": str(args.output), "elapsed_seconds": report["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
