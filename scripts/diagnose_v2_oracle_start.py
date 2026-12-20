"""Compare autonomous v2 rollout with one gold-surface start on I1.

Run through tools/limited_run.py; the probe never supplies dependency labels,
roles, or concepts with the forced start token.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PureWindowsPath
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from scripts.run_v2_spec import in_capped_job
from ziwago.v2_spec.config import HARD, Config
from ziwago.v2_spec.data import load_cached_corpus
from ziwago.v2_spec.experiments import implicit_closure_probe, make_model
from ziwago.v2_spec.state import BOUNDARY_WORDS, EOS_TOKEN, STOP, State, Token


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def trace_neighbors(decoder, label):
    records = []
    original = decoder.memory.retrieve

    def retrieve(key, *args, **kwargs):
        result = original(key, *args, **kwargs)
        if len(records) < 5:
            order = np.argsort(-np.asarray(result.similarities))[:5]
            neighbors = []
            for rank, offset in enumerate(order, 1):
                index = int(result.indices[offset])
                record = decoder.memory.records[index]
                neighbors.append({"rank": rank, "record_index": index,
                    "similarity": float(result.similarities[offset]),
                    "word": record.token.text, "lemma": record.token.lemma,
                    "upos": record.token.upos, "role": record.role,
                    "concept": int(record.concept), "boundary": record.boundary})
            records.append({"position": len(records), "scenario": label,
                "route": result.route, "previous_node": kwargs.get("previous_node"),
                "z": np.asarray(key, dtype=np.float64).tolist(),
                "z_norm": float(np.linalg.norm(key)),
                "top5": neighbors,
                "top5_upos_counts": dict(Counter(row["upos"] for row in neighbors))})
        return result

    decoder.memory.retrieve = retrieve
    return records, original


def first_target(trace, target_surface):
    rows = [row for row in trace
            if isinstance(row.get("prediction"), (list, tuple))
            and row["prediction"] and row["prediction"][0] == target_surface]
    if not rows:
        return None
    row = rows[0]
    return {"position": row.get("position"), "surface": target_surface,
            "depth": row.get("depth"), "action": row.get("action"),
            "next_depth": row.get("next_depth"),
            "pop_hit": row.get("action") == "POP" and int(row.get("depth", 0)) > 0}


def autonomous_baseline(model, max_steps):
    decoder = model._decoder()
    neighbors, original = trace_neighbors(decoder, "autonomous_baseline")
    try:
        result = decoder.run(document=None, mode="autonomous", oracle_concept=False,
                             oracle_boundary=False, max_steps=max_steps, trace=True)
    finally:
        decoder.memory.retrieve = original
    return {"termination": result["termination"], "steps": result["steps"],
            "predictions": result["predictions"], "trace": result["trace"],
            "target_slept": first_target(result["trace"], "slept"),
            "top5_neighbors": neighbors}


def oracle_start(model, start_token, target_surface, max_steps):
    decoder = model._decoder()
    state = State(model.vectors, model.automaton, model.config)
    neighbors, original = trace_neighbors(decoder, "oracle_start")
    trace, predictions = [], []
    try:
        baseline_choice, _, first_info = decoder.step(state, previous_node=None)
        previous_node = first_info["retrieval"].node
        before = {"role": state.r, "depth": state.p, "predicate": state.predicate}
        # Surface-only intervention: the source token was found in train, but
        # its UD role/head/deprel are intentionally discarded here.
        update = state.advance(start_token)
        state.last_word = start_token.text
        predictions.append((start_token.text, update["next_role"],
                            model.vocabulary.concept(start_token), "NONE"))
        trace.append({"position": 0, "kind": "oracle_start", "state_before": before,
            "baseline_word": baseline_choice[0] if baseline_choice else None,
            "prediction": [start_token.text, update["next_role"],
                           model.vocabulary.concept(start_token), "NONE"],
            "action": update["action"], "next_state": state.r, "depth": 0,
            "next_depth": state.p})
        previous_prediction = start_token.lemma.lower()
        termination = "budget"
        # The prompt token does not consume the continuation budget, matching
        # model.generate(prompt=..., max_steps=...).
        for position in range(1, max_steps + 1):
            chosen, generated, info = decoder.step(state, previous_node)
            retrieval = info["retrieval"]
            previous_node = retrieval.node
            if chosen is None:
                termination = "no_candidates"
                trace.append({"position": position, "prediction": None,
                              "state": state.r, "depth": state.p,
                              "termination": termination})
                break
            predictions.append(chosen)
            row = {"position": position, "state": state.r, "depth": state.p,
                   "predicate": state.predicate, "prediction": list(chosen),
                   "route": retrieval.route,
                   "top5_words": [[word, float(score)] for word, score in
                                  list(info["scores"].items())[:5] if np.isfinite(score)]}
            if chosen[0] == "EOS":
                trace.append({**row, "action": "STAY", "next_state": "START",
                              "next_depth": 0})
                state.advance(EOS_TOKEN)
                termination = "eos"
                break
            boundary = (generated.text in HARD or generated.text in BOUNDARY_WORDS
                        or (generated.text == "," and previous_prediction in STOP))
            previous_prediction = generated.lemma.lower()
            update = state.advance(generated, predicted_role=chosen[1],
                                   predicted_concept=chosen[2], boundary=boundary)
            state.last_word = generated.text
            trace.append({**row, "action": update["action"], "next_state": state.r,
                          "next_depth": state.p, "boundary": boundary})
            if boundary and state.p == 0:
                previous_node = None
    finally:
        decoder.memory.retrieve = original
    return {"gold_start": {"text": start_token.text, "lemma": start_token.lemma,
                            "upos": start_token.upos},
            "termination": termination, "predictions": predictions, "trace": trace,
            "target_slept": first_target(trace, target_surface),
            "top5_neighbors": neighbors}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path,
                        default=Path("D:/Ziwago18-storage/v1_spec/annotated_ud2000.json"))
    parser.add_argument("--train-count", type=int, default=300)
    parser.add_argument("--dev-count", type=int, default=1)
    parser.add_argument("--test-count", type=int, default=1)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if not in_capped_job():
        parser.error("Run under tools/limited_run.py with RAM <=55% and CPU <=50%")
    output_windows = PureWindowsPath(str(args.output))
    if output_windows.drive.lower() != "d:" or not output_windows.is_absolute():
        parser.error("Output must be an absolute D: path")
    if not args.output.parent.is_dir() or args.output.exists():
        parser.error("Output parent must exist and output must be new")
    if args.train_count < 1 or args.dev_count < 1 or args.test_count < 1 or args.epochs < 1 or args.max_steps < 1:
        parser.error("Counts, epochs and max-steps must be positive")
    if not args.seeds or len(args.seeds) != len(set(args.seeds)) or min(args.seeds) < 0:
        parser.error("Seeds must be distinct nonnegative integers")

    documents, corpus = load_cached_corpus(args.cache, args.train_count, args.dev_count, args.test_count)
    probe = implicit_closure_probe()
    target_position = probe["target_closures"][0][0]
    gold_start = probe["document"][0]
    training_matches = [token for document in documents["train"] for token in document
                        if token.text == gold_start.text]
    if not training_matches:
        raise ValueError(f"Oracle start {gold_start.text!r} is absent from selected train documents")
    first_match = training_matches[0]
    start_token = Token(first_match.text, first_match.lemma, first_match.upos)
    started = perf_counter()
    report = {"schema": "ziwago-v2-oracle-start-1", "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "source_version": Config.load().version,
        "protocol": {"construction": probe["name"], "target_surface": probe["document"][target_position].text,
            "target_position": target_position, "gold_start_surface": start_token.text,
            "gold_start_source": "first I1 fixture token, exact text verified in selected train split",
            "train_surface_occurrences": len(training_matches),
            "gold_role_head_deprel_passed": False,
            "oracle_boundary": False, "epochs": args.epochs, "max_steps": args.max_steps},
        "corpus": corpus, "counts": {"train_documents": len(documents["train"]),
            "train_tokens": sum(map(len, documents["train"]))},
        "runs": [], "acceptance": "not_evaluated",
        "sources": {str(path): sha256(path) for path in (
            Path(__file__), ROOT / "scripts/run_v2_spec.py",
            ROOT / "ziwago/v2_spec/decoder.py", ROOT / "ziwago/v2_spec/state.py",
            ROOT / "ziwago/v2_spec/learning.py", args.cache)}}

    from dataclasses import asdict
    for seed in args.seeds:
        config = replace(Config.load(), seed=seed, automaton="trained", index_backend="exact",
                         epochs=args.epochs, max_steps=args.max_steps)
        model = make_model("full", config)
        training_report = model.fit(documents["train"])
        baseline = autonomous_baseline(model, args.max_steps)
        oracle = oracle_start(model, start_token, probe["document"][target_position].text,
                              args.max_steps)
        local = training_report.get("local_learning", {})
        report["runs"].append({"seed": seed, "config": asdict(config),
            "fit": {"status": training_report.get("status"),
                    "N_mem": training_report.get("N_mem"),
                    "implicit_pop": local.get("counters", {}).get("implicit_pop", 0),
                    "executed_action_counts": local.get("executed_action_counts", {}),
                    "sampled_action_counts": local.get("sampled_action_counts", {})},
            "baseline_autonomous": baseline, "oracle_start_autonomous": oracle})
        report["elapsed_seconds"] = perf_counter() - started
        args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2),
                               encoding="utf-8")
    report["status"] = "complete"
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    report["elapsed_seconds"] = perf_counter() - started
    args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2),
                           encoding="utf-8")
    print(json.dumps({"output": str(args.output), "status": report["status"],
        "results": [{"seed": run["seed"],
            "baseline_termination": run["baseline_autonomous"]["termination"],
            "baseline_slept": run["baseline_autonomous"]["target_slept"],
            "oracle_termination": run["oracle_start_autonomous"]["termination"],
            "oracle_slept": run["oracle_start_autonomous"]["target_slept"],
            "oracle_first5_routes": [row["route"] for row in
                run["oracle_start_autonomous"]["top5_neighbors"]]}
            for run in report["runs"]]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
