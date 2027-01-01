"""Last comparison: challenge apparent invariance within an observed parent class."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .experiment import pack, structure
from .sandbox import World
from .transfer import compare


def run(seeds):
    groups = defaultdict(dict)
    for seed in seeds:
        _, source = structure(World(seed, "chain"))
        for scenario in ("target", "foreign"):
            world = World(seed, scenario)
            history, _ = world.observations()
            for n in (96, 160, 256):
                first = compare(world, history, n, source)
                second = compare(world, history, n, source, test_aliases=True)
                for k, v in first.items():
                    if k.startswith("auto_"):
                        second["prior_" + k[5:]] = v
                groups[f"{scenario}_{n}"][str(seed)] = second
    return {k: pack(rows) for k, rows in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = {"diagnosis": run(range(8601, 8613)), "fresh": run(range(8801, 8813))}
    if args.check:
        expected = json.loads(Path(__file__).with_name("invariance.json").read_text())
        if data != expected:
            raise SystemExit("different invariance results")
        print("Exact replay:", ", ".join(data))
    else:
        print(json.dumps(data, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
