"""Build a high-precision BA44 verb-form lexicon from the local UD EWT train split.

This is a lexical resource build, not a model checkpoint or a test. It reads the
already-installed treebank and writes a small provenance-pinned JSON asset.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import tempfile


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "data" / "ud_ewt_2.15" / "en_ewt-ud-train.conllu"
DEFAULT_OUTPUT = ROOT / "ziwago" / "cognition" / "language" / "assets" / "ud_ewt_verb_lexicon.json"
VERB_UPOS = {"VERB", "AUX"}


def build(source: Path, threshold: float, min_form_count: int) -> dict:
    source_bytes = source.read_bytes()
    form_tags: dict[str, Counter[str]] = defaultdict(Counter)
    form_lemmas: dict[str, Counter[str]] = defaultdict(Counter)
    verb_valency: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    sentences = tokens = 0
    sentence_rows = []

    def finish_sentence() -> None:
        nonlocal sentences
        if not sentence_rows:
            return
        sentences += 1
        children: dict[int, list[list[str]]] = defaultdict(list)
        for row in sentence_rows:
            try:
                children[int(row[6])].append(row)
            except ValueError:
                continue
        for row in sentence_rows:
            if row[3] != "VERB":
                continue
            lemma = row[2].casefold()
            verb_valency[lemma][0] += 1
            token_id = int(row[0])
            has_object_evidence = any(
                child[7].split(":", 1)[0] in {"obj", "iobj", "ccomp", "xcomp"}
                or child[7] == "obl:arg"
                for child in children.get(token_id, ())
            )
            verb_valency[lemma][1] += int(has_object_evidence)

    for raw_line in source_bytes.decode("utf-8").splitlines():
        line = raw_line.rstrip()
        if not line:
            finish_sentence()
            sentence_rows.clear()
            continue
        if line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) < 8 or "-" in fields[0] or "." in fields[0]:
            continue
        form, lemma, upos = fields[1].casefold(), fields[2].casefold(), fields[3]
        if not form or not lemma:
            continue
        sentence_rows.append(fields)
        tokens += 1
        form_tags[form][upos] += 1
        if upos in VERB_UPOS:
            form_lemmas[form][lemma] += 1
    finish_sentence()

    entries = {}
    for form, tags in form_tags.items():
        total = sum(tags.values())
        verb_total = sum(tags[tag] for tag in VERB_UPOS)
        if total < min_form_count or verb_total / total < threshold:
            continue
        lemma_counts = form_lemmas[form]
        if not lemma_counts:
            continue
        entries[form] = lemma_counts.most_common(1)[0][0]

    transitive_lemmas = sorted(
        lemma for lemma, (count, object_count) in verb_valency.items()
        if count >= 3 and object_count / count >= 0.70
    )
    return {
        "schema": "ziwago.ba44_ud_verb_lexicon.v1",
        "source": "Universal Dependencies English EWT 2.15 train split",
        "source_file": source.name,
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "confidence_threshold": float(threshold),
        "minimum_form_count": int(min_form_count),
        "transitivity_object_evidence_threshold": 0.70,
        "minimum_verb_occurrences_for_transitivity": 3,
        "sentences": int(sentences),
        "tokens": int(tokens),
        "upos_scope": sorted(VERB_UPOS),
        "entry_count": len(entries),
        "entries": dict(sorted(entries.items())),
        "transitive_lemmas": transitive_lemmas,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--confidence", type=float, default=0.90)
    parser.add_argument("--min-form-count", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not 0.5 < args.confidence <= 1.0:
        parser.error("--confidence must be in (0.5, 1.0]")
    if args.min_form_count < 1:
        parser.error("--min-form-count must be at least 1")
    if not args.source.is_file():
        parser.error(f"UD source file not found: {args.source}")
    if args.output.exists() and not args.overwrite:
        parser.error(f"Output exists; pass --overwrite to replace it: {args.output}")

    payload = build(args.source, args.confidence, args.min_form_count)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=args.output.parent,
                                     prefix=args.output.name + ".", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        stream.write("\n")
        stream.flush()
    temporary.replace(args.output)
    summary = {key: payload[key] for key in (
        "schema", "source", "source_sha256", "confidence_threshold", "minimum_form_count",
        "transitivity_object_evidence_threshold", "minimum_verb_occurrences_for_transitivity",
        "sentences", "tokens", "entry_count")}
    summary["transitive_lemma_count"] = len(payload["transitive_lemmas"])
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
