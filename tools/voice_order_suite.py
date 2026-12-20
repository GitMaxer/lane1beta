"""Build a fixed train/heldout voice suite without loading the model runtime."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import unicodedata


ROOT = Path(__file__).resolve().parents[1]
TRAIN_FILES = ("voice_train.json", "voice_add.json", "voice_ru_train.json")
EVAL_FILES = ("voice_eval.json", "voice_ru_eval.json")

# Each train row names a known fact/example. Heldout selections below are
# paraphrases of these examples; targets are checked against the train target.
TRAIN_KEYS = {
    "voice_train.json": [
        "en_france", "en_italy", "en_tokyo", "en_bees", "en_plants",
        "en_essay", "en_python_reverse", "en_files",
    ],
    "voice_add.json": ["en_spain"],
    "voice_ru_train.json": ["ru_tokyo", "ru_bees", "ru_france"],
}
HELDOUT = (
    ("en_france", "voice_eval.json", 0),
    ("en_italy", "voice_eval.json", 1),
    ("en_tokyo", "voice_eval.json", 2),
    ("en_bees", "voice_eval.json", 3),
    ("en_plants", "voice_eval.json", 4),
    ("en_essay", "voice_eval.json", 5),
    ("en_python_reverse", "voice_eval.json", 6),
    ("en_files", "voice_eval.json", 7),
    # Evaluation's Spain target is null; this paraphrase has the known answer.
    ("en_spain", "voice_ru_eval.json", 9),
    ("ru_tokyo", "voice_ru_eval.json", 3),
    ("ru_bees", "voice_ru_eval.json", 4),
    ("ru_france", "voice_ru_eval.json", 5),
)


def load_rows(path: Path) -> list[list[str | None]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise ValueError(f"{path.name}: expected a JSON list")
    rows = []
    for i, row in enumerate(value):
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError(f"{path.name}[{i}]: expected [question, answer]")
        q, a = row
        if not isinstance(q, str) or not q.strip():
            raise ValueError(f"{path.name}[{i}]: question must be non-empty text")
        if a is not None and (not isinstance(a, str) or not a.strip()):
            raise ValueError(f"{path.name}[{i}]: answer must be non-empty text or null")
        rows.append([q.strip(), a.strip() if isinstance(a, str) else None])
    return rows


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"\w+", text, flags=re.UNICODE))


def build() -> tuple[list[list[str]], list[list[str]]]:
    train: list[list[str]] = []
    target_by_key: dict[str, str] = {}
    train_questions: set[str] = set()
    train_answer_by_question: dict[str, str] = {}

    for filename in TRAIN_FILES:
        rows = load_rows(ROOT / "tools" / filename)
        keys = TRAIN_KEYS[filename]
        if len(rows) != len(keys):
            raise ValueError(f"{filename}: expected {len(keys)} rows, got {len(rows)}")
        for key, (question, answer) in zip(keys, rows, strict=True):
            if answer is None:
                raise ValueError(f"{filename}: train answer for {key} is null")
            normalized_question = normalize(question)
            previous = train_answer_by_question.get(normalized_question)
            if previous is not None and previous != answer:
                raise ValueError(f"Contradictory train answers for {question!r}")
            train_answer_by_question[normalized_question] = answer
            train_questions.add(normalized_question)
            if key in target_by_key and target_by_key[key] != answer:
                raise ValueError(f"Contradictory known targets for {key}")
            target_by_key[key] = answer
            train.append([question, answer])

    eval_rows = {name: load_rows(ROOT / "tools" / name) for name in EVAL_FILES}
    heldout: list[list[str]] = []
    seen_heldout: set[str] = set()
    seen_keys: set[str] = set()
    for key, filename, index in HELDOUT:
        rows = eval_rows[filename]
        if index < 0 or index >= len(rows):
            raise ValueError(f"{filename}[{index}] does not exist")
        question, answer = rows[index]
        if answer is None:
            raise ValueError(f"{filename}[{index}] is null; heldout needs a known target")
        if key not in target_by_key:
            raise ValueError(f"Heldout question references unknown fact {key}")
        if answer != target_by_key[key]:
            raise ValueError(f"Contradictory heldout target for {key}: {answer!r}")
        normalized_question = normalize(question)
        if normalized_question in train_questions:
            raise ValueError(f"Heldout repeats a train question verbatim: {question!r}")
        if normalized_question in seen_heldout:
            raise ValueError(f"Repeated heldout question: {question!r}")
        if key in seen_keys:
            raise ValueError(f"Repeated heldout fact key: {key}")
        heldout.append([question, answer])
        seen_heldout.add(normalized_question)
        seen_keys.add(key)

    if seen_keys != set(target_by_key):
        missing = sorted(set(target_by_key) - seen_keys)
        raise ValueError(f"Missing heldout paraphrases for known examples: {missing}")
    return train, heldout


def write_suite(out_dir: Path) -> None:
    train, heldout = build()
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "all_train.json": train,
        "heldout.json": heldout,
        "reversed.json": list(reversed(heldout)),
        "interleaved.json": heldout[::2] + heldout[1::2],
    }
    existing = [name for name in outputs if (out_dir / name).exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite: {', '.join(existing)}")
    for name, rows in outputs.items():
        with (out_dir / name).open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(rows, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    print(json.dumps({
        "out": str(out_dir.resolve()),
        "train_rows": len(train),
        "heldout_rows": len(heldout),
        "permutation_rows": len(outputs["reversed.json"]),
        "files": list(outputs),
    }, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    write_suite(args.out)


if __name__ == "__main__":
    main()
