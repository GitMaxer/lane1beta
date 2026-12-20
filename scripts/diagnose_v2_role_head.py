"""Role-head autopsy on the first three I1 transitions.

Trains matched exact-retrieval models at tau_gumbel=1.0 and 0.1, then runs a
gold-surface Oracle Start plus a separate role-only counterfactual on the
no-comma relative-clause fixture. Run through tools/limited_run.py.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_v2_spec import in_capped_job
from ziwago.v2_spec.config import ACTIONS, ROLES, Config
from ziwago.v2_spec.data import load_cached_corpus
from ziwago.v2_spec.experiments import implicit_closure_probe, make_model
from ziwago.v2_spec.learning import gold_action_features, gold_actions
from ziwago.v2_spec.state import BOUNDARY_WORDS, HARD, STOP, State, Token


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _softmax(logits):
    logits = np.asarray(logits, dtype=np.float64)
    values = np.exp(logits - np.max(logits))
    return values / values.sum()


def _gumbel_temperature_control(role_logits, seed=2025):
    """Same-noise hard samples at two taus isolate tau's actual effect."""
    rng = np.random.default_rng(seed)
    uniform = np.clip(rng.random(len(role_logits)), 1e-12, 1.0 - 1e-12)
    noise = -np.log(-np.log(uniform))
    result = {}
    for tau in (1.0, 0.1):
        relaxed = _softmax((np.asarray(role_logits) + noise) / tau)
        result[str(tau)] = {
            "hard_role": ROLES[int(np.argmax(relaxed))],
            "max_relaxed_probability": float(np.max(relaxed)),
            "probabilities": {role: float(probability)
                              for role, probability in zip(ROLES, relaxed)},
        }
    result["same_noise_hard_role_invariant"] = (
        result["1.0"]["hard_role"] == result["0.1"]["hard_role"])
    return result


def _top_neighbors(decoder, retrieval, limit=5):
    order = np.argsort(-np.asarray(retrieval.similarities))[:limit]
    result = []
    for rank, offset in enumerate(order, 1):
        index = int(retrieval.indices[offset])
        record = decoder.memory.records[index]
        result.append({"rank": rank, "record_index": index,
                       "similarity": float(retrieval.similarities[offset]),
                       "word": record.token.text, "upos": record.token.upos,
                       "role": record.role, "concept": int(record.concept),
                       "boundary": record.boundary,
                       "node": int(decoder.memory.S.record_nodes[index])})
    return result


def _gold_surface_evidence(decoder, retrieval, scores, gold_surface, query):
    similarities = np.asarray(retrieval.similarities)
    order = np.argsort(-similarities)
    matching_ranks = [rank for rank, offset in enumerate(order, 1)
                      if decoder.memory.records[int(retrieval.indices[offset])].token.text == gold_surface]
    all_similarities = decoder.memory.keys @ np.asarray(query, dtype=np.float64)
    gold_record_ids = [index for index, record in enumerate(decoder.memory.records)
                       if record.token.text == gold_surface]
    best_gold_record = (min(gold_record_ids,
        key=lambda index: (-float(all_similarities[index]), index)) if gold_record_ids else None)
    global_rank = (1 + int(np.count_nonzero(all_similarities > all_similarities[best_gold_record]))
                   + int(np.count_nonzero((all_similarities == all_similarities[best_gold_record])
                                          & (np.arange(len(all_similarities)) < best_gold_record)))
                   if best_gold_record is not None else None)
    supported_words = {decoder.memory.records[int(index)].token.text
                       for index in retrieval.indices}
    finite_scores = [(word, score) for word, score in scores.items() if math.isfinite(score)]
    finite_scores.sort(key=lambda item: -item[1])
    score_rank = next((rank for rank, (word, _) in enumerate(finite_scores, 1)
                       if word == gold_surface), None)
    return {"surface": gold_surface,
        "in_record_shortlist": bool(matching_ranks),
        "best_record_rank_by_similarity": min(matching_ranks) if matching_ranks else None,
        "record_occurrences_in_shortlist": len(matching_ranks),
        "best_matching_record_global_rank": global_rank,
        "best_matching_record_similarity": (float(all_similarities[best_gold_record])
                                            if best_gold_record is not None else None),
        "in_decoder_word_support": gold_surface in supported_words,
        "base_word_probability": float(retrieval.probabilities[0].get(gold_surface, 0.0)),
        "decoder_score": (float(scores[gold_surface]) if gold_surface in scores else None),
        "decoder_score_rank": score_rank,
        "neighbor_words_top32": [decoder.memory.records[int(retrieval.indices[offset])].token.text
                                  for offset in order[:32]]}


def _phi_dump(state, token, gold_phi):
    phi = state.phi(token)
    segments = {
        "current_role_embedding": phi[0:64],
        "input_class_embedding": phi[64:128],
        "candidate_surface_embedding": phi[128:192],
        "stack_features": phi[192:200],
        "local_event_history": phi[200:264],
        "parent_role": phi[264:274],
        "predicate_flags_current_parent": phi[274:276],
        "last_three_surface_context": phi[276:340],
    }
    return {
        "dimension": int(phi.size),
        "norm": float(np.linalg.norm(phi)),
        "gold_phi_l2": float(np.linalg.norm(phi - gold_phi)),
        "gold_phi_cosine": float(np.dot(phi, gold_phi) /
                                  max(np.linalg.norm(phi) * np.linalg.norm(gold_phi), 1e-12)),
        "vector": phi.tolist(),
        "segments": {name: {"norm": float(np.linalg.norm(value)),
                            "vector": np.asarray(value).tolist()}
                     for name, value in segments.items()},
        "state": {"role": state.r, "depth": state.p,
                  "stack_actions_depth": state._stack_features().tolist(),
                  "parent_frames": len(state._frames),
                  "parent_role": (state._frames[-1]["r"] if state._frames else None),
                  "parent_context_present": bool(state._frames),
                  "predicate_current": state.predicate,
                  "predicate_parent": (state._frames[-1]["predicate"]
                                       if state._frames else None),
                  "surface_words": list(state.surface_words),
                  "event_history_norm": float(np.linalg.norm(state.l)),
                  "binding_norm": float(np.linalg.norm(state.B))},
    }


def _head_dump(model, state, token, role_gumbel_seed):
    automaton = model.automaton
    phi = state.phi(token)
    hidden = np.maximum(automaton.W_1 @ phi, 0.0)
    role_logits = automaton.W_state @ hidden
    action_logits = automaton.W_act @ hidden
    role_probabilities = _softmax(role_logits)
    action_probabilities = _softmax(action_logits)
    raw_role = ROLES[int(np.argmax(role_probabilities))]
    raw_action = ACTIONS[int(np.argmax(action_probabilities))]
    manual_role, manual_action = automaton.manual_successor(state.r, token)
    previous_counters = automaton.counters.copy()
    executed_role, executed_action = automaton.predict(state, token)
    automaton.counters.clear()
    automaton.counters.update(previous_counters)
    return {
        "role_classes": list(ROLES),
        "role_logits": {role: float(value) for role, value in zip(ROLES, role_logits)},
        "role_probabilities": {role: float(value)
                               for role, value in zip(ROLES, role_probabilities)},
        "nine_non_eos_role_probabilities": {
            role: float(role_probabilities[ROLES.index(role)])
            for role in ROLES if role != "EOS"},
        "eos_role_probability": float(role_probabilities[ROLES.index("EOS")]),
        "action_logits": {action: float(value) for action, value in zip(ACTIONS, action_logits)},
        "action_probabilities": {action: float(value)
                                 for action, value in zip(ACTIONS, action_probabilities)},
        "raw_argmax": {"role": raw_role, "action": raw_action},
        "manual_transition": {"role": manual_role, "action": manual_action},
        "executed_after_fallback": {"role": executed_role, "action": executed_action},
        "same_logits_gumbel_tau_control": _gumbel_temperature_control(
            role_logits, role_gumbel_seed),
    }


def _surface_only_rollout(model, probe, start_surface, max_steps, gumbel_seed,
                          force_start_role=None):
    decoder = model._decoder()
    state = State(model.vectors, model.automaton, model.config)
    labels = gold_actions(probe["document"], model.config.d_max)
    gold_phi = gold_action_features(probe["document"], labels, model.vectors)
    gold_start = probe["document"][0]
    start_token = Token(start_surface, gold_start.lemma, gold_start.upos)
    rows = []
    previous_node = None
    previous_prediction = start_token.lemma.lower()
    termination = "three_step_limit"

    for position in range(min(3, len(probe["document"]))):
        if position == 0:
            # Capture the retrieval that would have selected the first word, but
            # inject only its surface into the state transition below.
            query = decoder.key_function(state)
            baseline_choice, _, info = decoder.step(state, previous_node)
            retrieval = info["retrieval"]
            previous_node = retrieval.node
            token = start_token
            chosen_fields = None
            source = "surface_only_gold_start"
        else:
            query = decoder.key_function(state)
            chosen_fields, token, info = decoder.step(state, previous_node)
            retrieval = info["retrieval"]
            previous_node = retrieval.node
            if chosen_fields is None:
                termination = "no_candidates"
                rows.append({"position": position, "termination": termination,
                             "state": {"role": state.r, "depth": state.p}})
                break
            if chosen_fields[0] == "EOS":
                termination = "eos"
                rows.append({"position": position, "chosen": list(chosen_fields),
                             "route": retrieval.route, "top5_neighbors": _top_neighbors(decoder, retrieval),
                             "state": {"role": state.r, "depth": state.p},
                             "termination": termination})
                state.advance(Token("EOS", "eos", "EOS"))
                break
            if chosen_fields[0] == "BOUNDARY_CANDIDATE":
                termination = "synthetic_boundary"
                rows.append({"position": position, "chosen": list(chosen_fields),
                             "route": retrieval.route, "top5_neighbors": _top_neighbors(decoder, retrieval),
                             "state": {"role": state.r, "depth": state.p},
                             "termination": termination})
                break
            source = "decoder_prediction"

        live_phi = _phi_dump(state, token, gold_phi[position])
        head = _head_dump(model, state, token, gumbel_seed + position)
        expected = probe["document"][position]
        if position == 0:
            if force_start_role is None:
                update = state.advance(token)
            else:
                # Causal role-only control: preserve the model's action choice,
                # replace only its first next-role sample with the supplied role.
                previous_sample = model.automaton._rollout_sample
                model.automaton._rollout_sample = (
                    force_start_role, head["raw_argmax"]["action"])
                try:
                    update = state.advance(token)
                finally:
                    model.automaton._rollout_sample = previous_sample
            chosen = [token.text, update["next_role"],
                      model.vocabulary.concept(token), "NONE"]
        else:
            boundary = bool(token.text in HARD or token.text in BOUNDARY_WORDS
                            or (token.text == "," and previous_prediction in STOP)
                            or chosen_fields[3] == "BOUNDARY")
            update = state.advance(token, predicted_role=chosen_fields[1],
                                   predicted_concept=chosen_fields[2], boundary=boundary)
            chosen = list(chosen_fields)
        state.last_word = token.text
        rows.append({"position": position, "source": source,
            "role_intervention": ("gold_role_only" if position == 0 and force_start_role is not None
                                  else None),
            "input": {"word": token.text, "lemma": token.lemma, "upos": token.upos},
            "gold_at_aligned_position": {"word": expected.text, "role": expected.role,
                                         "action": labels[position]},
            "surface_matches_gold": token.text == expected.text,
            "phi": live_phi, "role_head": head,
            "retrieval": {"route": retrieval.route,
                          "node": retrieval.node,
                          "gold_surface_evidence": _gold_surface_evidence(
                              decoder, retrieval, info["scores"], expected.text, query),
                          "baseline_choice": (list(baseline_choice) if position == 0 else None),
                          "top5_neighbors": _top_neighbors(decoder, retrieval),
                          "top5_scores": [[word, float(score)] for word, score in
                                          list(info["scores"].items())[:5]
                                          if math.isfinite(score)]},
            "selected_tuple": chosen,
            "transition": {"next_role": update["next_role"], "action": update["action"],
                           "next_depth": state.p, "event_role": update.get("event_role"),
                           "closure_ready": update.get("closure_ready"),
                           "counters": dict(state.counters)}})
        previous_prediction = token.lemma.lower()
        if position > 0 and (boundary and state.p == 0):
            previous_node = None

    target_surface = probe["document"][probe["target_closures"][0][0]].text
    return {"termination": termination, "target_surface": target_surface,
            "target_reached": any(row.get("input", {}).get("word") == target_surface for row in rows),
            "steps": rows}


def run_condition(documents, probe, seed, epochs, max_steps, tau, gumbel_seed):
    config = Config.load()
    from dataclasses import replace
    config = replace(config, seed=seed, automaton="trained", index_backend="exact",
                     epochs=epochs, max_steps=max_steps, tau_gumbel=tau,
                     scheduled_sampling_rate=0.0)
    model = make_model("full", config)
    tick = perf_counter()
    training = model.fit(documents["train"])
    rollout = _surface_only_rollout(model, probe, probe["document"][0].text,
                                    max_steps, gumbel_seed)
    role_oracle = _surface_only_rollout(model, probe, probe["document"][0].text,
        max_steps, gumbel_seed, force_start_role=probe["document"][0].role)
    step0 = rollout["steps"][0]
    return {"tau_gumbel": tau, "config": {"seed": seed, "epochs": epochs,
            "index_backend": config.index_backend, "scheduled_sampling_rate": 0.0},
        "training_seconds": perf_counter() - tick,
        "training_report": {"N_mem": training["N_mem"],
            "loss_by_epoch": training["local_learning"].get("loss_by_epoch"),
            "updates": training["local_learning"].get("updates")},
        "first_step": {"input": step0["input"], "gold": step0["gold_at_aligned_position"],
            "phi_norm": step0["phi"]["norm"], "phi_gold_l2": step0["phi"]["gold_phi_l2"],
            "role_head": step0["role_head"], "transition": step0["transition"],
            "empty_stack_context": {key: step0["phi"]["state"][key] for key in (
                "role", "depth", "stack_actions_depth", "parent_frames", "parent_role",
                "parent_context_present", "predicate_current", "predicate_parent",
                "event_history_norm", "binding_norm")},
            "phi_segment_norms": {name: value["norm"]
                                  for name, value in step0["phi"]["segments"].items()}},
        "rollout": rollout,
        "role_oracle_start": {"intervention": "force only gold role on first surface; preserve predicted action",
                              "forced_role": probe["document"][0].role,
                              "rollout": role_oracle}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path,
                        default=Path("D:/Ziwago18-storage/v1_spec/annotated_ud2000.json"))
    parser.add_argument("--train-count", type=int, default=300)
    parser.add_argument("--dev-count", type=int, default=1)
    parser.add_argument("--test-count", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=3)
    parser.add_argument("--gumbel-seed", type=int, default=2025)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if not in_capped_job():
        parser.error("Run under tools/limited_run.py with RAM <=55% and CPU <=50%")
    if min(args.train_count, args.dev_count, args.test_count, args.epochs, args.max_steps) < 1:
        parser.error("Counts, epochs and max-steps must be positive")
    output = PureWindowsPath(str(args.output))
    if output.drive.lower() != "d:" or not output.is_absolute() or args.output.suffix.lower() != ".json":
        parser.error("--output must be a .json file on absolute D: path")
    if not args.output.parent.is_dir() or args.output.exists():
        parser.error("Output parent must exist and output file must be new")
    if not args.cache.is_file():
        parser.error(f"Cache file does not exist: {args.cache}")
    args.output.with_suffix(".run.log")

    started = perf_counter()
    documents, corpus = load_cached_corpus(args.cache, args.train_count,
                                           args.dev_count, args.test_count)
    probe = implicit_closure_probe()
    first = probe["document"][0]
    matches = [token for document in documents["train"] for token in document
               if token.text == first.text]
    if not matches:
        raise ValueError(f"Oracle start {first.text!r} is absent from selected training split")
    report = {"schema": "ziwago-v2-role-head-autopsy-1", "status": "running",
        "version": Config.load().version, "started_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {"document": probe["name"], "first_three_gold_tokens": [
            {"word": token.text, "role": token.role} for token in probe["document"][:3]],
            "first_three_gold_actions": list(gold_actions(probe["document"])[:3]),
            "oracle_start_surface": first.text, "oracle_role_concept_head_passed": False,
            "oracle_lexical_fields": {"word": first.text, "lemma": first.lemma,
                                      "upos": first.upos,
                                      "role_concept_head_deprel": "not passed"},
            "role_only_counterfactual": "force first gold role; preserve role-head action; diagnostic only",
            "train_surface_occurrences": len(matches), "taus": [1.0, 0.1],
            "training_documents": len(documents["train"]), "epochs": args.epochs},
        "corpus": corpus, "conditions": [], "elapsed_seconds": 0.0,
        "sources": {str(path): sha256(path) for path in (
            Path(__file__), ROOT / "ziwago/v2_spec/config.py",
            ROOT / "ziwago/v2_spec/learning.py", ROOT / "ziwago/v2_spec/state.py",
            ROOT / "ziwago/v2_spec/decoder.py", args.cache)}}
    for tau in (1.0, 0.1):
        report["conditions"].append(run_condition(documents, probe, args.seed,
            args.epochs, args.max_steps, tau, args.gumbel_seed))
        report["elapsed_seconds"] = perf_counter() - started
    report["status"] = "complete"
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    report["elapsed_seconds"] = perf_counter() - started
    args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2),
                           encoding="utf-8")
    print(json.dumps({"output": str(args.output), "status": report["status"],
                      "version": report["version"], "elapsed_seconds": report["elapsed_seconds"]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
