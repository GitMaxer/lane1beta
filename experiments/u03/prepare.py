"""Rebuild the categorical counts from pinned UD 2.15 sources. See data/UD03.md."""
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import sys

FILES = {
    "es_ancora-dev": "e257745f4c339be53d5158867a28a2bfbcb98d890db86faa324e5f45f0284afc",
    "fr_gsd-dev": "1ac1c2c2dc8fc1df3d5db9a576b3486bf776b77adb968902a3acbffa1b4314b7",
    "ro_rrt-dev": "6e940a2dfd3c1ded9859f2fa5c9b1edb687cd0b4b9d99c6496f7cc729b8742d9",
    "pt_bosque-dev": "f8a67abae12fbab85a3995204a6459d1958c11065062d4ea5349d6b914e78f81",
    "en_ewt-dev": "14a82ce2c4c4648c3e7c4efc76872c85c5f4c39643fcb7f9c91a45a58157a270",
    "ro_rrt-test": "9084ce9ae5f43d25ff39e66f42f3d2e41e85030891beccb1eb70fed444fbe3f4",
    "pt_bosque-test": "9a824650b7a02cf411f6e09b39e8fb423c85e1a5fb3a55b87e7f4c0c2ea5b3bb",
    "en_ewt-test": "0612e45914359e4b36d187ef2bfeaf66fc8933210925be985c5fbf6a9e311036",
}
BASE = ("verb.form", "verb.mood", "verb.root", "verb.aux")
EXTRA = ("object.tag", "object.number", "object.pronType", "object.det")


def extract(rows):
    by_id = {r[0]: r for r in rows}

    def feature(token, key):
        return dict(pair.split("=", 1) for pair in token[5].split("|") if "=" in pair).get(key, "_")

    def child(token, dep):
        return str(int(any(r[6] == token[0] and r[7].split(":")[0] == dep for r in rows)))

    for obj in rows:
        verb = by_id.get(obj[6])
        if (obj[7].split(":")[0] == "obj" and obj[3] in ("NOUN", "PROPN", "PRON")
                and verb and verb[3] == "VERB"):
            return (feature(verb, "VerbForm"), feature(verb, "Mood"), str(int(verb[6] == "0")),
                    child(verb, "aux"), obj[3], feature(obj, "Number"), feature(obj, "PronType"),
                    child(obj, "det"), "OV" if int(obj[0]) < int(verb[0]) else "VO")


def aggregate(folder):
    seen = set()
    for part, pin in FILES.items():
        raw = (folder / (part.replace("-", "-ud-") + ".conllu")).read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError(part)
        counts = Counter()
        for sentence in raw.decode().strip().split("\n\n"):
            rows = [r for line in sentence.splitlines()
                    if (r := line.split("\t"))[0].isdigit()]
            key = tuple(r[1].casefold() for r in rows)
            if key not in seen:
                seen.add(key)
                if (values := extract(rows)):
                    counts[values] += 1
        for values, count in sorted(counts.items()):
            yield (part, *values, count)


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("part", *BASE, *EXTRA, "order", "count"))
    writer.writerows(aggregate(Path(sys.argv[1])))
