"""Find a held-out no-comma POP example whose consumed surfaces are in train memory.

Read-only corpus scan. Run via tools/limited_run.py; no model is trained here.
The candidate must have a gold PUSH/POP frame, a predicate inside the child,
a verb at the POP target, and every surface in the prefix through that target
present in the full pinned training split.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PureWindowsPath
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_v2_spec import in_capped_job
from ziwago.v2_spec.config import Config
from ziwago.v2_spec.data import load_cached_corpus
from ziwago.v2_spec.learning import gold_actions
from ziwago.v2_spec.state import HARD, input_class


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _document_candidates(document, split, document_id, train_counts, train_sequences):
    actions = gold_actions(document)
    stack, results = [], []
    for position, action in enumerate(actions[:len(document)]):
        if action == "PUSH":
            stack.append(position)
            continue
        if action != "POP" or not stack:
            continue
        opener = stack.pop()
        target = document[position]
        prefix = document[:position + 1]
        relevant_issues = [issue for issue in actions.report["issues"]
                           if issue.get("position") in range(opener, position + 1)]
        if (input_class(document[opener]) != "COMP" or relevant_issues
                or actions.depths[position] < 1 or target.upos != "VERB"
                or target.text in {",", *HARD}):
            continue
        child = document[opener + 1:position]
        if not any(token.upos == "VERB" for token in child):
            continue
        if any(token.text == "," or token.text in HARD for token in document[opener:position]):
            continue
        if any(token.text not in train_counts for token in prefix):
            continue
        sentence = tuple(token.text for token in document)
        if sentence in train_sequences:
            continue
        results.append({
            "split": split, "document_index": document_id,
            "sentence": " ".join(sentence), "surfaces": list(sentence),
            "prefix_through_pop": [token.text for token in prefix],
            "prefix_length": len(prefix),
            "opener_position": opener, "marker": document[opener].text,
            "marker_upos": document[opener].upos,
            "child_predicates": [token.text for token in child if token.upos == "VERB"],
            "pop_position": position, "pop_surface": target.text,
            "pop_upos": target.upos, "pre_pop_depth": int(actions.depths[position]),
            "gold_actions_through_pop": list(actions[:position + 1]),
            "prefix_train_counts": {token.text: int(train_counts[token.text])
                                    for token in prefix},
            "all_prefix_surfaces_in_train_memory": True,
            "exact_sentence_seen_in_train": False,
            "gold_action_issues": relevant_issues,
        })
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path,
                        default=Path("D:/Ziwago18-storage/v1_spec/annotated_ud2000.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if not in_capped_job():
        parser.error("Run under tools/limited_run.py with RAM <=55% and CPU <=50%")
    output = PureWindowsPath(str(args.output))
    if output.drive.lower() != "d:" or not output.is_absolute() or output.suffix.lower() != ".json":
        parser.error("--output must be a .json file on absolute D: path")
    if not args.output.parent.is_dir() or args.output.exists():
        parser.error("Output parent must exist and output file must be new")
    if not args.cache.is_file():
        parser.error(f"Cache file does not exist: {args.cache}")

    corpus, corpus_report = load_cached_corpus(args.cache)
    train_counts = Counter(token.text for document in corpus["train"] for token in document)
    train_sequences = {tuple(token.text for token in document) for document in corpus["train"]}
    candidates = []
    for split in ("dev", "test"):
        for document_id, document in enumerate(corpus[split]):
            candidates.extend(_document_candidates(document, split, document_id,
                                                   train_counts, train_sequences))
    candidates.sort(key=lambda row: (row["prefix_length"], row["pop_position"], row["split"],
                                     row["document_index"]))
    report = {"schema": "ziwago-v2-oov-free-pop-search-1", "version": Config.load().version,
        "status": "complete", "finished_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {"search_splits": ["dev", "test"], "train_memory_split": "train",
            "constraint": "all exact surfaces through target POP exist in full train memory",
            "structural_constraints": ["gold PUSH opener", "child contains VERB",
                "gold POP at a non-punctuation VERB", "no comma or hard punctuation in clause",
                "no exact sentence duplicate in train"],
            "candidates_found": len(candidates)},
        "corpus": corpus_report,
        "train_memory_vocabulary": {"documents": len(corpus["train"]),
            "surface_types": len(train_counts), "records_excluding_EOS": sum(train_counts.values()),
            "pop_surface_counts": {word: int(train_counts[word])
                                   for word in ("The", "dog", "that", "barked", "slept")}},
        "candidates": candidates[:100],
        "sources": {str(path): sha256(path) for path in (Path(__file__), args.cache)},
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2),
                           encoding="utf-8")
    print(json.dumps({"output": str(args.output), "status": report["status"],
                      "candidates": len(candidates),
                      "train_documents": len(corpus["train"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
