#!/usr/bin/env python3
"""Fit a small supervised PUSH/POP policy from UD English EWT.

Only the official UD train split updates the policy. The dev split reports a
held-out diagnostic; the test split is deliberately untouched. This builder
does not load or modify an organism checkpoint.
"""
from __future__ import annotations

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAIN = ROOT / "data" / "ud_ewt_2.15" / "en_ewt-ud-train.conllu"
DEFAULT_DEV = ROOT / "data" / "ud_ewt_2.15" / "en_ewt-ud-dev.conllu"
DEFAULT_OUTPUT = ROOT / "ziwago" / "cognition" / "language" / "assets" / "ud_ewt_frame_policy.json"
CLAUSE_RELATIONS = frozenset({"acl", "advcl", "ccomp", "xcomp", "csubj", "parataxis"})
SUBJECT_RELATIONS = frozenset({"nsubj", "csubj"})
OBJECT_RELATIONS = frozenset({"obj", "iobj", "obl:arg", "ccomp", "xcomp"})
CONTENT_UPOS = frozenset({"NOUN", "PROPN", "PRON", "VERB", "AUX"})
RELATIVE_MARKER_FORMS = frozenset({
    "that", "which", "who", "whom", "whose", "what", "when", "where", "why",
    "whatever", "whichever", "whoever", "whomever", "whenever", "wherever",
})
SAFE_FRAME_MARKER_FORMS = RELATIVE_MARKER_FORMS | frozenset({
    "while", "because", "if", "although", "before", "after", "since",
    "whether", "until", "though", "unless", "once", "as", "whereas",
    "whilst", "than", "to", "for", "provided", "assuming", "given",
})
FEATURES = (
    "bias", "candidate_marker", "candidate_verb", "candidate_noun",
    "previous_content", "inside_frame", "closure_ready", "parent_frame_open",
    "predicate_seen", "subject_seen", "object_seen", "candidate_eos",
)
ACTION_NAMES = ("STAY", "PUSH", "POP", "POP_PUSH")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_sentences(path: Path):
    sentence = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        if not line:
            if sentence:
                yield sentence
                sentence = []
            continue
        if line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) < 8 or "-" in fields[0] or "." in fields[0]:
            continue
        try:
            token_id = int(fields[0])
            head = int(fields[6])
        except ValueError:
            continue
        sentence.append({
            "id": token_id, "form": fields[1], "lemma": fields[2].casefold(),
            "upos": fields[3], "head": head, "deprel": fields[7],
        })
    if sentence:
        yield sentence


def _descendants(head: int, children: dict[int, list[dict]]) -> set[int]:
    result, todo = set(), list(children.get(head, ()))
    while todo:
        row = todo.pop()
        token_id = int(row["id"])
        if token_id in result:
            continue
        result.add(token_id)
        todo.extend(children.get(token_id, ()))
    return result


def _sentence_examples(sentence: list[dict]):
    by_id = {int(row["id"]): row for row in sentence}
    ids = sorted(by_id)
    children: dict[int, list[dict]] = defaultdict(list)
    for row in sentence:
        children[int(row["head"])].append(row)

    clauses = []
    markers: Counter[str] = Counter()
    frame_markers: Counter[str] = Counter()
    subject_relatives: Counter[str] = Counter()
    frame_marker_positions: set[int] = set()
    for root in sentence:
        relation = str(root["deprel"]).split(":", 1)[0]
        if relation not in CLAUSE_RELATIONS or int(root["head"]) == 0:
            continue
        subtree = _descendants(int(root["id"]), children) | {int(root["id"])}
        lexical = [by_id[token_id] for token_id in subtree
                   if token_id in by_id and by_id[token_id]["upos"] != "PUNCT"]
        if not lexical:
            continue
        start = min(int(row["id"]) for row in lexical)
        end = max(int(row["id"]) for row in lexical)
        next_content = next((token_id for token_id in ids if token_id > end
                             and by_id[token_id]["upos"] != "PUNCT"
                             and token_id not in subtree), None)
        pop_position = int(next_content) if next_content is not None else max(ids) + 1
        punctuation_between = any(
            end < token_id < pop_position and by_id[token_id]["upos"] == "PUNCT"
            for token_id in ids)
        parent_clause = None
        ancestors = []
        cursor = int(root["head"])
        seen = set()
        while cursor in by_id and cursor not in seen:
            seen.add(cursor)
            row = by_id[cursor]
            if str(row["deprel"]).split(":", 1)[0] in CLAUSE_RELATIONS:
                ancestors.append(cursor)
            cursor = int(row["head"])
        # Every subordinate clause is nested under the sentence's root frame,
        # even when its syntactic head is not another subordinate clause.
        parent_clause = ancestors[0] if ancestors else 0
        span = {
            "start": start, "end": end, "pop_position": pop_position,
            "head": int(root["id"]), "parent_clause": parent_clause,
            "subtree": subtree,
        }
        clauses.append(span)
        if str(root["deprel"]) == "acl:relcl":
            for child in children.get(int(root["id"]), ()):
                child_relation = str(child["deprel"]).split(":", 1)[0]
                if (child["upos"] in {"PRON", "DET"}
                        and str(child["form"]).casefold() in SAFE_FRAME_MARKER_FORMS
                        and child_relation in {
                        "nsubj", "csubj", "obj", "iobj", "obl", "det"}):
                    form = str(child["form"]).casefold()
                    frame_marker_positions.add(int(child["id"]))
                    markers[form] += 1
                    frame_markers[form] += 1
                    if str(child["deprel"]).split(":", 1)[0] in SUBJECT_RELATIONS:
                        subject_relatives[form] += 1
        for child in sentence:
            if (int(child["id"]) in subtree and child["deprel"] == "mark"
                    and child["form"].isalpha() and child["upos"] in {"SCONJ", "PART"}
                    and str(child["form"]).casefold() in SAFE_FRAME_MARKER_FORMS):
                markers[str(child["form"]).casefold()] += 1
                frame_markers[str(child["form"]).casefold()] += 1
                frame_marker_positions.add(int(child["id"]))
        span["punctuation_between"] = punctuation_between

    # Each position sees only the prefix before the candidate. EOS is an
    # explicit candidate at n+1, so terminal clause closures receive labels.
    ids_with_eos = [*ids, max(ids) + 1]
    rows_by_position = {int(row["id"]): row for row in sentence}
    examples = []
    for position in ids_with_eos:
        candidate = rows_by_position.get(position)
        is_eos = candidate is None
        form = "" if is_eos else str(candidate["form"]).casefold()
        upos = "EOS" if is_eos else str(candidate["upos"])
        previous = rows_by_position.get(position - 1)
        previous_content = bool(previous and previous["upos"] in CONTENT_UPOS)
        push_events = [span for span in clauses if span["start"] == position]
        pop_events = [span for span in clauses if span["pop_position"] == position]

        active = [span for span in clauses
                  if span["start"] < position <= span["pop_position"]]
        top = max(active, key=lambda span: span["start"]) if active else None
        # A complete child remains in the prefix state until the first outside
        # content token is consumed, including intervening punctuation.
        closure_ready = bool(top and top["end"] < position
                             and top["parent_clause"] is not None
                             and position <= top["pop_position"])
        parent_open = bool(top is not None or pop_events)
        predicate_seen = bool(top and int(top["head"]) < position)
        subject_seen = False
        object_seen = False
        if top:
            for child in children.get(int(top["head"]), ()):
                if int(child["id"]) >= position:
                    continue
                relation = str(child["deprel"])
                base_relation = relation.split(":", 1)[0]
                if base_relation in SUBJECT_RELATIONS:
                    subject_seen = True
                if (base_relation in OBJECT_RELATIONS
                        or relation == "obl:arg"):
                    object_seen = True

        candidate_marker = bool(position in frame_marker_positions)
        candidate_verb = upos in {"VERB", "AUX"}
        candidate_noun = (upos in {"NOUN", "PROPN"}
                          or (upos == "PRON" and position not in frame_marker_positions))
        features = [
            1.0, float(candidate_marker), float(candidate_verb), float(candidate_noun),
            float(previous_content), float(bool(active)), float(closure_ready),
            float(parent_open), float(predicate_seen), float(subject_seen),
            float(object_seen), float(is_eos),
        ]
        action = (1 if push_events else 0) + (2 if pop_events else 0)
        is_unpunctuated_pop = any(not span["punctuation_between"] for span in pop_events)
        examples.append((features, action, is_unpunctuated_pop))
    stats = {
        "tokens": len(sentence), "subordinate_clauses": len(clauses),
        "push_events": sum(int(span["start"] is not None) for span in clauses),
        "pop_events": sum(int(span["pop_position"] is not None) for span in clauses),
        "pop_without_punctuation": sum(
            int(not span["punctuation_between"]) for span in clauses),
        "markers": markers, "frame_markers": frame_markers,
        "subject_relatives": subject_relatives,
    }
    return examples, stats


def _collect(path: Path):
    features, labels = [], []
    unpunctuated_pop_mask = []
    sentences = tokens = clauses = pop_no_punct = 0
    marker_counts: Counter[str] = Counter()
    frame_marker_counts: Counter[str] = Counter()
    relative_counts: Counter[str] = Counter()
    for sentence in _read_sentences(path):
        examples, stats = _sentence_examples(sentence)
        sentences += 1
        tokens += stats["tokens"]
        clauses += stats["subordinate_clauses"]
        pop_no_punct += stats["pop_without_punctuation"]
        marker_counts.update(stats["markers"])
        frame_marker_counts.update(stats["frame_markers"])
        relative_counts.update(stats["subject_relatives"])
        for row_features, label, is_unpunctuated_pop in examples:
            features.append(row_features)
            labels.append(label)
            unpunctuated_pop_mask.append(is_unpunctuated_pop)
    return {
        "x": np.asarray(features, dtype=np.float32),
        "y": np.asarray(labels, dtype=np.int64),
        "unpunctuated_pop_mask": np.asarray(unpunctuated_pop_mask, dtype=np.bool_),
        "sentences": sentences, "tokens": tokens, "clauses": clauses,
        "pop_without_punctuation": pop_no_punct,
        "marker_counts": marker_counts, "frame_marker_counts": frame_marker_counts,
        "subject_relative_counts": relative_counts,
    }


def _fit(x: np.ndarray, y: np.ndarray, epochs: int = 120, lr: float = 0.35,
         l2: float = 0.002) -> np.ndarray:
    n_classes = len(ACTION_NAMES)
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    class_weights = np.where(counts > 0, len(y) / (n_classes * np.maximum(counts, 1)), 0.0)
    sample_weights = class_weights[y].astype(np.float32)
    sample_weights /= max(1e-9, float(sample_weights.mean()))
    weights = np.zeros((x.shape[1], n_classes), dtype=np.float32)
    targets = np.eye(n_classes, dtype=np.float32)[y]
    denom = max(1.0, float(sample_weights.sum()))
    for _ in range(epochs):
        logits = x @ weights
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
        grad = x.T @ ((probs - targets) * sample_weights[:, None]) / denom
        grad += l2 * weights
        weights -= lr * grad
    return weights


def _metrics(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> dict:
    logits = x @ weights
    predicted = logits.argmax(axis=1)
    counts = np.bincount(y, minlength=len(ACTION_NAMES))
    rows = {}
    f1s = []
    for action_id, name in enumerate(ACTION_NAMES):
        tp = int(((predicted == action_id) & (y == action_id)).sum())
        fp = int(((predicted == action_id) & (y != action_id)).sum())
        fn = int(((predicted != action_id) & (y == action_id)).sum())
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2.0 * precision * recall / max(1e-12, precision + recall)
        rows[name] = {"support": int(counts[action_id]), "precision": precision,
                      "recall": recall, "f1": f1}
        f1s.append(f1)
    rows["macro_f1"] = float(sum(f1s) / len(f1s))
    rows["accuracy"] = float((predicted == y).mean())
    return rows


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    return probabilities / np.maximum(probabilities.sum(axis=1, keepdims=True), 1e-12)


def _select_threshold(y: np.ndarray, probabilities: np.ndarray,
                      action_ids: set[int], action_index: int,
                      minimum_precision: float = 0.90) -> float:
    actual = np.isin(y, list(action_ids))
    best = ( -1.0, 0.5)
    for threshold in np.linspace(0.05, 0.95, 91):
        predicted = probabilities[:, action_index] >= threshold
        tp = int((actual & predicted).sum())
        precision = tp / max(1, int(predicted.sum()))
        recall = tp / max(1, int(actual.sum()))
        if precision >= minimum_precision and recall > best[0]:
            best = (recall, float(threshold))
    return best[1]


def _transition_metrics(y: np.ndarray, logits: np.ndarray,
                        unpunctuated_pop_mask: np.ndarray,
                        thresholds: dict[str, float]) -> dict:
    # Runtime acts on independent, structurally gated PUSH and POP evidence.
    probabilities = _softmax(logits)
    result = {}
    for name, action_ids, action_index in (("PUSH", {1, 3}, 1), ("POP", {2, 3}, 2)):
        actual = np.isin(y, list(action_ids))
        predicted_event = probabilities[:, action_index] >= float(thresholds[name])
        tp = int((actual & predicted_event).sum())
        fp = int((~actual & predicted_event).sum())
        fn = int((actual & ~predicted_event).sum())
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        result[name] = {"support": int(actual.sum()), "precision": precision,
                        "recall": recall,
                        "f1": 2.0 * precision * recall / max(1e-12, precision + recall)}
    mask = np.asarray(unpunctuated_pop_mask, dtype=np.bool_)
    no_comma_pop = np.isin(y, [2, 3]) & mask
    no_comma_predicted = probabilities[:, 2] >= float(thresholds["POP"])
    result["POP_without_punctuation"] = {
        "support": int(no_comma_pop.sum()),
        "recall": float((no_comma_pop & no_comma_predicted).sum()
                        / max(1, int(no_comma_pop.sum()))),
    }
    return result


def build(train: Path, dev: Path) -> dict:
    train_data = _collect(train)
    dev_data = _collect(dev)
    train_counts = np.bincount(train_data["y"], minlength=len(ACTION_NAMES))
    raw_weights = _fit(train_data["x"], train_data["y"])
    calibrated_weights = raw_weights.copy()
    # Class-balanced CE improves minority gradients but distorts posteriors.
    # Undo its artificial prior at the intercept before using probabilities.
    class_priors = train_counts / max(1, int(train_counts.sum()))
    calibrated_weights[0, :] += np.log(np.maximum(class_priors, 1e-12)).astype(np.float32)
    # The live head uses class-balanced evidence with structural legality masks.
    # Corrected posteriors are retained for calibration comparison, not runtime:
    # they collapse PUSH and unpunctuated POP recall on this dev split.
    weights = raw_weights
    train_probabilities = _softmax(train_data["x"] @ weights)
    thresholds = {
        "PUSH": _select_threshold(train_data["y"], train_probabilities, {1, 3}, 1),
        "POP": _select_threshold(train_data["y"], train_probabilities, {2, 3}, 2),
    }
    weights_payload = weights.tolist()
    return {
        "schema": "ziwago.ba44_ud_frame_policy.v1",
        "source": "Universal Dependencies English EWT 2.15",
        "train_file": train.name, "train_sha256": _sha256(train),
        "dev_file": dev.name, "dev_sha256": _sha256(dev),
        "test_split_used": False,
        "features": list(FEATURES), "actions": list(ACTION_NAMES),
        "weights": weights_payload,
        "prior_corrected_weights": calibrated_weights.tolist(),
        "training": {
            "sentences": train_data["sentences"], "tokens": train_data["tokens"],
            "subordinate_clauses": train_data["clauses"],
            "pop_without_punctuation": train_data["pop_without_punctuation"],
            "action_counts": {name: int(train_counts[i])
                              for i, name in enumerate(ACTION_NAMES)},
            "marker_forms": dict(train_data["marker_counts"].most_common()),
            "frame_marker_forms": dict(train_data["frame_marker_counts"].most_common()),
            "subject_relative_forms": dict(train_data["subject_relative_counts"].most_common()),
            "optimizer": {"name": "class_balanced_multiclass_cross_entropy",
                          "epochs": 120, "learning_rate": 0.35, "l2": 0.002,
                          "runtime_transition_mask": "candidate_type_and_frame_legality",
                          "prior_corrected_head_not_used_at_runtime": True,
                          "runtime_minimum_train_precision": 0.90,
                          "runtime_event_thresholds": thresholds},
        },
        "validation": {
            "sentences": dev_data["sentences"], "tokens": dev_data["tokens"],
            "subordinate_clauses": dev_data["clauses"],
            "pop_without_punctuation": dev_data["pop_without_punctuation"],
            "action_counts": {name: int(value) for name, value in zip(
                ACTION_NAMES, np.bincount(dev_data["y"], minlength=len(ACTION_NAMES)))},
            "metrics": _metrics(dev_data["x"], dev_data["y"], weights),
            "prior_corrected_metrics": _metrics(
                dev_data["x"], dev_data["y"], calibrated_weights),
            "transition_metrics": _transition_metrics(
                dev_data["y"], dev_data["x"] @ weights,
                dev_data["unpunctuated_pop_mask"], thresholds),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--dev", type=Path, default=DEFAULT_DEV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not args.train.is_file() or not args.dev.is_file():
        parser.error("UD train and dev files must exist")
    if args.output.exists() and not args.overwrite:
        parser.error(f"Output exists; pass --overwrite: {args.output}")
    payload = build(args.train, args.dev)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=args.output.parent,
                                     prefix=args.output.name + ".", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        stream.write("\n")
        stream.flush()
    temporary.replace(args.output)
    print(json.dumps({"schema": payload["schema"], "output": str(args.output.resolve()),
                      "train": payload["training"], "validation": payload["validation"]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
