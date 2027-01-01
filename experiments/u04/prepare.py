"""Rebuild UD04 counts from UD 2.15 files, preserving the original UD03 panels."""
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import sys
from ..u03.prepare import BASE, EXTRA, FILES, extract

NEW = {
    "es_gsd-dev": "d5018974cb6a4adb03435f76ac4914a388f4fc763b35b6c4a6a2dc27874b0dff",
    "ca_ancora-dev": "bfcb95de30b6ea0b250619386a281add3e2bbd153804a89da4dbe2938ad28199",
    "de_gsd-dev": "11bd2515df2b6487833f11c2d237b8f10318c4cd2643276600242b6b2666c185",
    "ru_gsd-dev": "4d322830d74e8d35f4b93742718cb758a8d528d1029564f4598c08f76441f99f",
    "es_gsd-test": "37612cb7cc13eab62e6f95b06504a31f252ecc56acb52a06d142bf872318b872",
    "ca_ancora-test": "f68ff102b9bf8bc197be3262a1caf25682683c4db4c648663c7a791bfbfa115f",
    "de_gsd-test": "9d6776ee3a9a4897bac0b015aa78533f577f19595fb0af66b91178d1f900465f",
    "ru_gsd-test": "fa3642959614db06fdab2d7464af8a0873c70d0a2b5758758231d0ef725821ea",
}


def aggregate(original, extra):
    seen = set()
    for part, pin in {**FILES, **NEW}.items():
        folder = original if part in FILES else extra
        raw = (folder / (part.replace("-", "-ud-")+".conllu")).read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError(part)
        counts = Counter()
        for sentence in raw.decode().strip().split("\n\n"):
            rows = [r for line in sentence.splitlines() if (r := line.split("\t"))[0].isdigit()]
            key = tuple(r[1].casefold() for r in rows)
            if key in seen:
                continue
            seen.add(key)
            if part in NEW and (values := extract(rows)):
                counts[values] += 1
        for values, count in sorted(counts.items()):
            yield (part, *values, count)


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("part", *BASE, *EXTRA, "order", "count"))
    writer.writerows(aggregate(Path(sys.argv[1]), Path(sys.argv[2])))
