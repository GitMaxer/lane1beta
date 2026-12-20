"""Train on the pinned full train split and free-run the selected valid POP case.

The held-out case is selected by find_v2_oov_free_pop_case.py. Every surface
through the gold POP target is verified against the 2000-document train memory.
Run only through tools/limited_run.py.
"""
from __future__ import annotations

import argparse
from collections import Counter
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
from ziwago.v2_spec.config import ACTIONS, HARD, ROLES, Config
from ziwago.v2_spec.data import gold_fields, load_cached_corpus
from ziwago.v2_spec.learning import gold_actions
from ziwago.v2_spec.model import FrontierModel
from ziwago.v2_spec.state import BOUNDARY_WORDS, State


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def exact_surface_rank(memory, key, surface):
    """Rank a gold surface against every exact train key, outside the k=32 slice."""
    if surface is None:
        return None
    ids = np.arange(len(memory.records))
    similarities = memory.keys @ key
    order = np.lexsort((ids, -similarities))
    matching = [rank for rank, row in enumerate(order, 1)
                if memory.records[int(row)].token.text == surface]
    if not matching:
        return {"best_rank": None, "best_similarity": None,
                "hits_at_k": {str(k): 0 for k in (32, 64, 128, 256, 512)}}
    best_rank = matching[0]
    best_row = int(order[best_rank - 1])
    return {"best_rank": int(best_rank),
            "best_similarity": float(similarities[best_row]),
            "hits_at_k": {str(k): int(any(rank <= k for rank in matching))
                          for k in (32, 64, 128, 256, 512)}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path,
                        default=Path("D:/Ziwago18-storage/v1_spec/annotated_ud2000.json"))
    parser.add_argument("--case-report", type=Path, required=True)
    parser.add_argument("--case-number", type=int, default=0,
                        help="Zero-based row in the search report candidates list")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=64)
    parser.add_argument("--oracle-start", action="store_true",
                        help="Consume the first gold surface with predicted fields, then free-run")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if not in_capped_job():
        parser.error("Run under tools/limited_run.py with RAM <=55% and CPU <=50%")
    if args.epochs < 1 or args.max_steps < 1 or args.case_number < 0:
        parser.error("epochs/max-steps must be positive and case-number nonnegative")
    output = PureWindowsPath(str(args.output))
    if output.drive.lower() != "d:" or not output.is_absolute() or output.suffix.lower() != ".json":
        parser.error("--output must be a .json file on absolute D: path")
    if not args.output.parent.is_dir() or args.output.exists():
        parser.error("Output parent must exist and output file must be new")
    if not args.cache.is_file() or not args.case_report.is_file():
        parser.error("Cache and OOV-free case report must exist")

    search_report = json.loads(args.case_report.read_text(encoding="utf-8"))
    if search_report.get("version") != Config.load().version:
        raise ValueError("Case search report and runtime config versions do not match")
    candidates = search_report.get("candidates", [])
    if args.case_number >= len(candidates):
        raise ValueError("Requested case number is not present in search report")
    case = candidates[args.case_number]
    documents, corpus_report = load_cached_corpus(args.cache)
    split, document_index = case["split"], int(case["document_index"])
    if split not in {"dev", "test"} or document_index >= len(documents[split]):
        raise ValueError("Selected candidate split/index is invalid")
    target = list(documents[split][document_index])
    if [token.text for token in target] != case["surfaces"]:
        raise ValueError("Cached selected case differs from the search-report tokens")
    train_counts = Counter(token.text for document in documents["train"] for token in document)
    missing = sorted({token.text for token in target[:int(case["pop_position"]) + 1]
                      if train_counts[token.text] == 0})
    if missing:
        raise ValueError(f"Selected prefix contains surfaces absent from train memory: {missing}")
    if tuple(token.text for token in target) in {
            tuple(token.text for token in document) for document in documents["train"]}:
        raise ValueError("Held-out case exactly duplicates a train sentence")

    config = Config.load()
    from dataclasses import replace
    config = replace(config, seed=args.seed, epochs=args.epochs, max_steps=args.max_steps,
                     automaton="trained", index_backend="exact", scheduled_sampling_rate=0.0)
    model = FrontierModel(config)
    started = perf_counter()
    training = model.fit(documents["train"])
    decoder = model._decoder()
    retrieval_rows = []
    original_retrieve = decoder.memory.retrieve

    def log_retrieval(key, *positional, **keywords):
        retrieval = original_retrieve(key, *positional, **keywords)
        position = (1 if args.oracle_start else 0) + len(retrieval_rows)
        expected = target[position].text if position < len(target) else None
        order = np.argsort(-np.asarray(retrieval.similarities))[:5]
        top5 = []
        for rank, offset in enumerate(order, 1):
            record_id = int(retrieval.indices[offset])
            record = decoder.memory.records[record_id]
            top5.append({"rank": rank, "record_index": record_id,
                         "similarity": float(retrieval.similarities[offset]),
                         "word": record.token.text, "upos": record.token.upos,
                         "role": record.role, "boundary": record.boundary})
        expected_probability = (float(retrieval.probabilities[0].get(expected, 0.0))
                                if expected is not None else None)
        exact_rank = exact_surface_rank(decoder.memory, key, expected) if position <= 2 else None
        retrieval_rows.append({"position": position, "query_norm": float(np.linalg.norm(key)),
            "route": retrieval.route, "previous_node": keywords.get("previous_node"),
            "expected_surface": expected,
            "expected_surface_in_word_support": (expected in retrieval.probabilities[0]
                                                   if expected is not None else None),
            "expected_surface_base_probability": expected_probability,
            "expected_surface_exact_global_rank": exact_rank,
            "top5_neighbors": top5,
            "retrieval_word_top5": [[word, float(probability)] for word, probability in
                                    list(retrieval.probabilities[0].items())[:5]]})
        return retrieval

    decoder.memory.retrieve = log_retrieval
    seed_prefix = [target[0]] if args.oracle_start else []
    try:
        result = decoder.run(document=target, mode="autonomous", oracle_concept=False,
                             oracle_boundary=False, max_steps=args.max_steps, trace=True,
                             seed_prefix=seed_prefix)
    finally:
        decoder.memory.retrieve = original_retrieve
    gold_actions_for_target = gold_actions(target)
    target_position = int(case["pop_position"])

    # Separate oracle-prefix probe: autonomous generation may diverge before
    # reaching the relative marker, so inspect the trained heads and retrieval
    # at gold-prefix states without mixing these measurements into free-run.
    probe_positions = {int(case["opener_position"]), target_position}
    for surface in case["child_predicates"]:
        probe_positions.update(i for i, token in enumerate(target) if token.text == surface)
    for surface in ("goals",):
        probe_positions.update(i for i, token in enumerate(target) if token.text == surface)
    probe_labels = gold_actions(target, config.d_max)
    probe_fields = gold_fields(target, model.vectors.vocabulary)
    probe_state = State(model.vectors, model.automaton, config)
    probe_previous_node = None
    gold_prefix_probes = []
    for probe_position, probe_token in enumerate(target[:max(probe_positions) + 1]):
        probe_retrieval = original_retrieve(
            model.key_function(probe_state), previous_node=probe_previous_node, force_exact=True)
        probe_key = model.key_function(probe_state)
        expected_surface = probe_token.text
        role_probs, action_probs = model.automaton.probabilities(probe_state, probe_token)
        joint_probs = model.automaton.joint_probabilities(probe_state, probe_token)
        raw_role = ROLES[int(np.argmax(role_probs))]
        raw_action = ACTIONS[int(np.argmax(action_probs))]
        joint_best = np.unravel_index(int(np.argmax(joint_probs)), joint_probs.shape)
        gold_role_index = ROLES.index(probe_token.role)
        gold_role_action_probs = joint_probs[gold_role_index]
        gold_role_action = ACTIONS[int(gold_role_action_probs.argmax())]
        effective_role, effective_action = model.automaton.predict(probe_state, probe_token)
        if probe_position in probe_positions:
            top5 = []
            order = np.argsort(-np.asarray(probe_retrieval.similarities))[:5]
            for rank, offset in enumerate(order, 1):
                record_id = int(probe_retrieval.indices[offset])
                record = decoder.memory.records[record_id]
                top5.append({"rank": rank, "record_index": record_id,
                    "similarity": float(probe_retrieval.similarities[offset]),
                    "word": record.token.text, "upos": record.token.upos,
                    "role": record.role, "boundary": record.boundary})
            context = probe_labels.contexts[probe_position]
            closure_ready = bool(probe_state.p > 0 and probe_state.predicate_seen)
            row = {"position": probe_position, "surface": expected_surface,
                "gold_role": probe_token.role, "gold_action": probe_labels[probe_position],
                "gold_depth": probe_labels.depths[probe_position],
                "state_role": probe_state.r, "state_depth": probe_state.p,
                "state_predicate": probe_state.predicate,
                "state_matches_gold_context": (probe_state.r == context["role"] and
                    probe_state.p == context["depth"]),
                "role_head_argmax": raw_role,
                "role_head_probabilities": {role: float(role_probs[i])
                    for i, role in enumerate(ROLES)},
                "joint_head_argmax": {"role": ROLES[joint_best[0]],
                    "action": ACTIONS[joint_best[1]],
                    "probability": float(joint_probs[joint_best])},
                "joint_head_gold_role_action": gold_role_action,
                "joint_head_action_probabilities_conditioned_on_gold_role": {
                    action: float(gold_role_action_probs[i])
                    for i, action in enumerate(ACTIONS)},
                "joint_gold_role_action_probability": float(
                    joint_probs[gold_role_index, ACTIONS.index(probe_labels[probe_position])]),
                "action_head_argmax": raw_action,
                "action_head_probabilities": {action: float(action_probs[i])
                    for i, action in enumerate(ACTIONS)},
                "effective_prediction": {"role": effective_role, "action": effective_action},
                "pop_closure_ready": closure_ready,
                "retrieval_route": probe_retrieval.route,
                "expected_surface_in_word_support": expected_surface in probe_retrieval.probabilities[0],
                "expected_surface_base_probability": float(
                    probe_retrieval.probabilities[0].get(expected_surface, 0.0)),
                "expected_surface_exact_global_rank": exact_surface_rank(
                    decoder.memory, probe_key, expected_surface),
                "top5_neighbors": top5}
            if probe_position == target_position:
                # Apply the predicted transition to the oracle-fed target word;
                # this is a head/stack diagnostic, never counted as free-run.
                applied = probe_state.advance(probe_token,
                    predicted_concept=probe_fields[probe_position][2],
                    boundary=probe_token.text in HARD or probe_token.text in BOUNDARY_WORDS,
                    forced_action=gold_role_action,
                    predicted_state_role=probe_token.role)
                row["predicted_transition"] = {"action": applied["action"],
                    "depth_before": probe_labels.depths[probe_position],
                    "depth_after": probe_state.p,
                    "pop_applied": applied["action"] == "POP" and probe_state.p == 0}
            gold_prefix_probes.append(row)
        if probe_position != target_position:
            old_sample = model.automaton._rollout_sample
            model.automaton._rollout_sample = (
                probe_token.role, probe_labels[probe_position])
            try:
                probe_state.advance(probe_token,
                    predicted_role=probe_fields[probe_position][1],
                    predicted_concept=probe_fields[probe_position][2],
                    boundary=probe_token.text in HARD or probe_token.text in BOUNDARY_WORDS,
                    forced_action=probe_labels[probe_position])
            finally:
                model.automaton._rollout_sample = old_sample
        probe_previous_node = probe_retrieval.node
        if probe_token.text in HARD and probe_state.p == 0:
            probe_previous_node = None

    target_rows = [row for row in result["trace"] if row.get("position") == target_position]
    target_row = target_rows[0] if target_rows else None
    pop_events = [{"position": row["position"], "surface": row["prediction"][0],
                   "depth": row.get("depth"), "next_depth": row.get("next_depth")}
                  for row in result["trace"] if row.get("action") == "POP"]
    target_hit = bool(target_row and target_row.get("action") == "POP"
                      and int(target_row.get("depth", 0)) > 0
                      and target_row.get("prediction", [None])[0] == case["pop_surface"])
    report = {"schema": "ziwago-v2-oov-free-pop-run-1", "version": config.version,
        "status": "complete", "started_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": perf_counter() - started,
        "case": {**case, "target_gold_action": gold_actions_for_target[target_position],
                 "train_documents": len(documents["train"]),
                 "target_prefix_missing_train_surfaces": missing,
                 "target_prefix_surface_counts": {token.text: int(train_counts[token.text])
                    for token in target[:target_position + 1]}},
        "config": config.report(),
        "training": {"documents": training["documents"], "N_mem": training["N_mem"],
            "seconds": training["training_seconds"],
            "memory_replay": training.get("memory_replay"),
            "loss_by_epoch": training["local_learning"].get("loss_by_epoch"),
            "training_gold_POP_probe": training["local_learning"].get("training_gold_POP_probe"),
            "joint_training_gold_POP_probe": training["local_learning"].get(
                "joint_training_gold_POP_probe"),
            "gold_action_counts": training["local_learning"].get("gold_action_counts"),
            "executable_action_counts": training["local_learning"].get("executable_action_counts"),
            "constrained_gold_action_counts": training["local_learning"].get("constrained_gold_action_counts"),
            "action_class_weights": training["local_learning"].get("action_class_weights")},
        "free_run": {"mode": "autonomous", "oracle_boundary": False,
            "oracle_concept": False, "max_steps": args.max_steps,
            "seed_prefix_mode": "gold_surface_predicted_fields" if seed_prefix else "none",
            "seed_prefix_surfaces": [token.text for token in seed_prefix],
            "seed_trace": result["seed_trace"],
            "termination": result["termination"], "steps": result["steps"],
            "target_surface_reached_any_position": any(
                row.get("prediction", [None])[0] == case["pop_surface"] for row in result["trace"]),
            "target_position_prediction": (target_row.get("prediction") if target_row else None),
            "target_position_action": (target_row.get("action") if target_row else None),
            "target_position_depth": (target_row.get("depth") if target_row else None),
            "target_pop_hit": target_hit, "pop_events": pop_events,
            "counters": result["counters"], "diagnostics": result["diagnostics"],
            "trace": result["trace"], "retrieval_first32": retrieval_rows[:32]},
        "gold_prefix_diagnostics": {"mode": "oracle_prefix_not_free_run",
            "purpose": "inspect role/action heads and retrieval at gold prefix for who, child verb, goals, POP target",
            "probes": gold_prefix_probes},
        "acceptance": "not_evaluated",
        "sources": {str(path): sha256(path) for path in (
            Path(__file__), args.case_report, ROOT / "ziwago/v2_spec/model.py",
            ROOT / "ziwago/v2_spec/learning.py", ROOT / "ziwago/v2_spec/decoder.py",
            ROOT / "ziwago/v2_spec/state.py", args.cache)}}
    args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2),
                           encoding="utf-8")
    print(json.dumps({"output": str(args.output), "status": report["status"],
        "target_pop_hit": target_hit, "termination": result["termination"],
        "steps": result["steps"], "training_seconds": training["training_seconds"],
        "elapsed_seconds": report["elapsed_seconds"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
