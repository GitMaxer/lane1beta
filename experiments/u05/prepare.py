"""Rebuild UD05 from the pinned r2.15 files in one directory."""
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import sys
from ..u04.prepare import BASE, EXTRA, FILES, NEW, extract

TRAIN = {
    "ca_ancora-train": "43e50ea30d09bd6d55c31f787c1b43cc36ca226f0168ec30f0e16c017f704dc8",
    "de_gsd-train": "cb1326edce0e4f61847416235611ae6a15d0fed9c8e403c355a1edd9a23b2c77",
    "en_ewt-train": "a049fc40822e21593ff89ccd0a4b081443f09fae71b61f813c624aa598f6c566",
    "es_ancora-train": "e0d6b9d48da565000f774ce013ddd93db59a615e96a281853248f009f111a01e",
    "es_gsd-train": "81af0ef69a5ec0f9a8b37352057d06fd27a66f1e13f7d926562ea1ff5c335fdb",
    "fr_gsd-train": "a539328e9a2b3832ee904ed52ae653cfef6026ba8e99707024d9e3d0e67a730c",
    "pt_bosque-train": "b56d7124af821e2968302c38298904ec67af342304a33ae8a9dc4fa57df89648",
    "ro_rrt-train": "a4d1b848cc813ebb1a75b8c51b6b85f41e08e8ca179785802028f311bb4d0a4b",
    "ru_gsd-train": "2e6aeb49f69455fdfa9ed948e21a3fb3783a653d5a6439268dc2cbcfcab70353",
}


def aggregate(folder):
    seen = set()
    for part, pin in {**FILES, **NEW, **TRAIN}.items():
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
            if part in TRAIN and (values := extract(rows)):
                stamp = sha256("\x1f".join(key).encode()).digest()
                split = "pool" if int.from_bytes(stamp, "big") % 3 else "test"
                counts[(split, *values)] += 1
        for values, count in sorted(counts.items()):
            yield (part.split("-")[0], *values, count)


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("domain", "split", *BASE, *EXTRA, "order", "count"))
    writer.writerows(aggregate(Path(sys.argv[1])))
