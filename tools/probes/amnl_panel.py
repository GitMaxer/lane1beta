"""Frozen AMNL pilot panel. No task answers are inputs to vocabulary fitting."""

import json
import os
import statistics
import time
from collections import Counter
from pathlib import Path

from tools.probes.amnl_lattice import Lattice, digest

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (71, 173)
SIZE = 384
# A separate toy associative task. Same prompt pairs, different outcomes.
TEACH = (
    ("Mira saw", "red"),
    ("Mila saw", "blue"),
    ("Mira did not see", "blue"),
    ("Mila did not see", "red"),
)
EXTRA = (("Nora saw", "red"), ("Nola saw", "blue"))
RECALL = (("Mira saw", "red"), ("Mila saw", "blue"))
GENERAL = (
    ("Today Mira saw", "red"),
    ("Today Mila saw", "blue"),
    ("Seen by Mira", "red"),
    ("Seen by Mila", "blue"),
)
PAIRS = {
    "name": ("Mira saw", "Mila saw"),
    "novel": ("Kira saw", "Kima saw"),
    "negative": ("Ира видит", "Ира не видит"),
    "number": ("route 01", "route 10"),
    "order": ("Mira met Mila", "Mila met Mira"),
    "case": ("Mira saw", "mira saw"),
    "accent": ("café", "cafe\u0301"),
}
CALIBRATION = ("silver fox", "amber fox", "winter rain", "summer rain")


def corpus():
    docs = []
    for i in range(48):
        name = ("Lina", "Mira", "Mila", "Nika", "Mike", "Anne")[i % 6]
        animal = ("silver fox", "amber fox", "winter rain", "summer rain")[i % 4]
        color = ("red", "blue", "green")[(i // 4) % 3]
        verb = ("walk", "walking", "walked", "walker", "talking", "talked")[i % 6]
        ru = ("лес", "леса", "лесом", "след", "следы", "следом")[i % 6]
        docs.extend(
            [
                f"{name} saw {color} at gate {i:02d}.",
                f"{name} did not see {animal} near gate {i}.",
                f"we {verb} in the park by {animal} near {name} {i}.",
                f"Оля видит {ru} у реки {i}.",
                f"Ира не видит {ru} у дома {i:02d}.",
                f"the {color} light is on at {i}.",
                f"{color} {color} {i}",
            ]
        )
    return [s.encode() for s in docs]


def heldout():
    groups = {
        "names": [
            f"{n} saw {c} at gate 91."
            for n in ("Kira", "Kima", "Кира", "Кима")
            for c in ("red", "blue")
        ],
        "context": [
            f"{n} found {a} near the lake!"
            for n in ("Mira", "Mila")
            for a in CALIBRATION
        ],
        "syntax": [
            f"Was {a} seen by {n}?" for n in ("Mira", "Mila") for a in CALIBRATION
        ],
        "morphology": [f"{s} у реки" for s in ("лесами", "лесник", "следами", "лесной")]
        + ["talkers", "walkers", "talker", "walkable"],
        "contrast": list(dict.fromkeys(x for pair in PAIRS.values() for x in pair)),
    }
    out = {k: [s.encode() for s in v] for k, v in groups.items()}
    for path in ("README.md", "docs/ARCHITECTURE.md"):
        out[path] = [
            s for s in (ROOT / path).read_bytes().splitlines(keepends=True) if s.strip()
        ]
    return out


class Codec:
    def __init__(self, units, encode, model):
        self.units = tuple(units)
        self.encode = encode
        self.model = model
        if len(set(units)) != len(units) or not {bytes([i]) for i in range(256)} <= set(
            units
        ):
            raise ValueError("invalid or incomplete byte alphabet")

    def decode(self, ids):
        return b"".join(self.units[i] for i in ids)


def trained(name, docs, size):
    # Every byte is one private-use scalar. No normalization, spaces, unknown or special IDs.
    from tokenizers import Tokenizer, models, trainers

    alphabet = [chr(0xE000 + i) for i in range(256)]

    def lift(raw):
        return "".join(alphabet[b] for b in raw)

    model = Tokenizer(getattr(models, name)())
    trainer = getattr(trainers, name.title() + "Trainer")(
        initial_alphabet=alphabet, vocab_size=size, show_progress=False
    )
    model.train_from_iterator(map(lift, docs), trainer)
    if model.get_vocab_size() != size:
        raise ValueError((name, "unmatched vocabulary", model.get_vocab_size(), size))
    pieces = [bytes(ord(c) - 0xE000 for c in model.id_to_token(i)) for i in range(size)]
    return Codec(
        pieces, lambda raw: model.encode(lift(raw)).ids, model.to_str().encode()
    )


def gpt2():
    import tiktoken

    tk = tiktoken.get_encoding("gpt2")
    units = [tk.decode_single_token_bytes(i) for i in range(tk.eot_token)]
    fallback = {x[0]: i for i, x in enumerate(units) if len(x) == 1}

    def encode(raw):
        try:
            return tk.encode_ordinary(raw.decode())
        except UnicodeDecodeError:
            return [fallback[x] for x in raw]

    return Codec(
        units, encode, b"".join(len(x).to_bytes(2, "little") + x for x in units)
    )


def build():
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    docs = corpus()
    constructors = {
        "bytes": lambda: Lattice(),
        "amnl": lambda: Lattice.fit(docs, SIZE),
        "BPE": lambda: trained("BPE", docs, SIZE),
        "Unigram": lambda: trained("Unigram", docs, SIZE),
        "GPT2": gpt2,
    }
    models = {}
    results = {}
    for name, fn in constructors.items():
        start = time.perf_counter()
        models[name] = fn()
        results[name] = time.perf_counter() - start
        if name in ("amnl", "BPE", "Unigram") and len(models[name].units) != SIZE:
            raise ValueError("matched vocabulary failed")
    return models, results


def evaluate(folder):
    folder.mkdir(parents=True, exist_ok=True)
    models, times = build()
    groups = heldout()
    groups["train"] = corpus()
    for name, docs in groups.items():
        if name != "train" and set(docs) & set(groups["train"]):
            raise ValueError("overlap")
    report = {"sets": {}, "arms": {}}
    for group, docs in groups.items():
        report["sets"][group] = {
            "n": len(docs),
            "bytes": sum(map(len, docs)),
            "sha": digest(json.dumps([d.hex() for d in docs]).encode()),
        }
    for name, m in models.items():
        artifact = m.model if isinstance(m, Codec) else m.dumps().encode()
        if name in ("BPE", "Unigram", "amnl"):
            (folder / (name + ".json")).write_bytes(artifact)
        stats = report["arms"][name] = {
            "setup_s": times[name],
            "vocab_with_eos": len(m.units) + 1,
            "unit_bytes": sum(map(len, m.units)),
            "artifact_bytes": len(artifact),
            "sha": digest(artifact),
            "groups": {},
        }
        for group, docs in groups.items():
            batch = [m.encode(s) for s in docs]
            ok = sum(m.decode(ids) == s for ids, s in zip(batch, docs, strict=True))
            if ok != len(docs):
                raise ValueError((name, group, "loss"))
            elapsed = []
            for _ in range(5):
                start = time.perf_counter_ns()
                for s in docs:
                    m.encode(s)
                elapsed.append(time.perf_counter_ns() - start)
            row = stats["groups"][group] = {
                "ok": ok,
                "tokens": list(map(len, batch)),
                "median_encode_ns": statistics.median(elapsed),
            }
            if name == "amnl":
                row["levels"] = dict(Counter(m.levels[t] for ids in batch for t in ids))
                row["word_ceiling_tokens"] = sum(
                    len(m.encode(s, max_level="word")) for s in docs
                )
    (folder / "lexical.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


if __name__ == "__main__":
    import sys

    evaluate(Path(sys.argv[1]))
