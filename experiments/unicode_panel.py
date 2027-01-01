"""External counterexamples. UCD is read locally, no remote access at runtime."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import unicodedata as ud
from hkb import Fact, Role, Map, Law, inspect
from hkb.core import digest

PIN = "4e55acfdc32825a22e87670e9056a3bf94ad7c5400065778e9e10f8314372bcf"
URL = "https://www.unicode.org/Public/15.1.0/ucd/CaseFolding.txt"


def load_table(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError(f"expected unmodified {URL} with sha256 {PIN}")
    table = {}
    for line in raw.decode("utf-8").splitlines():
        content = line.partition("#")[0].strip()
        if not content:
            continue
        cp, mode, result, _ = [s.strip() for s in content.split(";")]
        if mode in ("C", "F"):
            table[chr(int(cp, 16))] = "".join(chr(int(v, 16)) for v in result.split())
    return table


def code(x):
    return " ".join(f"U+{ord(k):04X}" for k in x)


def run(path):
    table = load_table(path)
    subjects = [chr(i) for i in range(0x110000) if chr(i).lower() != chr(i).upper()]
    # All rows have the same provenance family even across implementations.
    # This is an external logical stress panel, not independent evidence.
    roles = tuple(Role(r, "string", "string") for r in ("upper", "lower", "fold"))
    pairs = set()
    for x in subjects:
        pairs.update([(x, "upper", x.upper()), (x.upper(), "lower", x.upper().lower()),
                      (x, "fold", table.get(x, x))])
    entities = {code(v): "string" for x, r, y in pairs for v in (x, y)}
    facts = tuple(Fact(str(i), "ucd", code(x), r, code(y), "unicode")
                  for i, (x, r, y) in enumerate(sorted(pairs)))
    world = Map(entities, roles, facts)
    law = Law("upper-lower", ("upper", "lower"), "fold")
    counts, mismatches, versions = Counter(), [], []
    for x in subjects:
        row, = inspect(world, law, "ucd", code(x))
        counts[row.status] += 1
        if x.casefold() != table.get(x, x):
            versions.append(code(x))
        if row.status == "dependent_mismatch":
            mismatches.append({"subject": code(x), "expected": row.expected,
                               "observed": row.observed[0].obj})
        assert (row.status == "dependent_mismatch") == (x.upper().lower() != table.get(x, x))
    return {"ucd": ud.unidata_version, "source": URL, "sha256": PIN, "rows": len(table),
            "cases": len(subjects), "facts": len(world.facts), "snapshot": world.version,
            "statuses": dict(counts), "python_casefold_disagreements": versions,
            "mismatch_digest": digest(mismatches), "examples": mismatches[:6],
            "mismatched_subjects": [m["subject"] for m in mismatches]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("table", nargs="?", type=Path,
                        default=Path("/usr/share/unicode/CaseFolding.txt"))
    args = parser.parse_args()
    print(json.dumps(run(args.table), indent=2))
