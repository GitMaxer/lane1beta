"""Derive the WALS panel from cldf-datasets/wals v2020.4. No network access."""
import argparse
import csv
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data" / "wals02.csv"
FIELDS = ("83A",) + tuple(str(i) + "A" for i in range(85, 95))
PINS = {
    "languages": "f802b0993bb0769a877e307e14bdb9ae471f06806a96e292e6ad6aec351b3060",
    "values": "2d672f80dbe8cf1839061af0301650bde60c326bbb486835c93ab7304b5b06cd",
}


def prepare(folder, output):
    def records(key):
        path = folder / (key + ".csv")
        if sha256(path.read_bytes()).hexdigest() != PINS[key]:
            raise ValueError(f"expected byte-exact CLDF v2020.4 {path.name}")
        with path.open(encoding="utf-8", newline="") as stream:
            yield from csv.DictReader(stream)
    families = {r["ID"]: r["Family"] for r in records("languages")}
    by_id = defaultdict(dict)
    for r in records("values"):
        role, key = r["Parameter_ID"], r["Language_ID"]
        if role in FIELDS:
            if not families[key] or role in by_id[key] or not r["Value"].isdigit():
                raise ValueError(f"invalid or duplicate field {role} for {key}")
            by_id[key][role] = r["Value"]
    with output.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["language", "family", *FIELDS])
        for key in sorted(by_id):
            writer.writerow([key, families[key], *(by_id[key].get(r, "") for r in FIELDS)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cldf", type=Path)
    parser.add_argument("--out", default=DATA, type=Path)
    args = parser.parse_args()
    prepare(args.cldf, args.out)
