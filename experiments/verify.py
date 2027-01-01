"""Fresh replay against the checked-in evidence. Timings are never pass criteria."""
import argparse
import json
from math import isclose
from pathlib import Path
from .benchmark import run, SEEDS, SIZES
from .challenge import run as challenge
from .unicode_panel import run as unicode_panel

HERE = Path(__file__).resolve().parents[1] / "evidence"


def check(got, expected, path):
    if type(got) is not type(expected):
        raise ValueError(f"{path}: inconsistent types")
    if isinstance(got, dict):
        if got.keys() != expected.keys():
            raise ValueError(f"{path}: inconsistent keys")
        for key in got:
            check(got[key], expected[key], path + "/" + key)
    elif isinstance(got, list):
        if len(got) != len(expected):
            raise ValueError(f"{path}: inconsistent lengths")
        for i, (a, b) in enumerate(zip(got, expected)):
            check(a, b, f"{path}/{i}")
    elif isinstance(got, float):
        if not isclose(got, expected, rel_tol=1e-8, abs_tol=1e-10):
            raise ValueError(f"{path}: {got} vs {expected}")
    elif got != expected:
        raise ValueError(f"{path}: {got} vs {expected}")


def verify(table=None):
    if not __debug__:
        raise ValueError("run without -O so experimental checks are active")
    def load(name):
        return json.loads((HERE / name).read_text(encoding="utf-8"))
    rows = load("benchmark.json")["runs"]
    first = load("initial_failure.json")
    panels = [(n,s) for n in SIZES for s in SEEDS]
    if len(rows) != len(panels) or len(first) != len(rows):
        raise ValueError("incomplete protocol")
    for pos, (n, seed) in enumerate(panels):
        current, journal = run(n, seed)
        if pos == 0:
            check(journal, (HERE / "review.jsonl").read_text(encoding="utf-8"), "journal")
        reference = rows[pos]
        for r in (current, reference):
            r["geometry"].pop("seconds")
        check(json.loads(json.dumps(current)), reference, f"{n}/{seed}")
        check(current["geometry"]["response_digest"], first[pos]["response_digest"], "predictions")
        if not current["passed"]:
            raise ValueError("protocol failed")
        print(f"{n} links, seed {seed} OK", flush=True)
    check(json.loads(json.dumps(challenge())), load("challenge.json"), "challenge")
    print("Source and ambiguity challenges OK")
    if table is None:
        print("Unicode skipped. Pass --unicode PATH for the pinned table.")
    else:
        check(unicode_panel(table), load("unicode.json"), "unicode")
        print("Unicode OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--unicode", type=Path)
    verify(parser.parse_args().unicode)
