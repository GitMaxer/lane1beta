"""Fresh r2.15 domains with all prior source sentences excluded."""
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import sys
from ..u05.prepare import BASE, EXTRA, FILES, NEW, TRAIN, extract

FRESH = {
    "nl_alpino-dev": "3d6ad878d8b7b362fd756da22ae230951233be1e5596743af772150c89ba346d",
    "nl_alpino-test": "f5b5000fcbb6745d42f7cccf3986bb2550f9b56a171b0d4808fb45d2df7972a2",
    "nl_alpino-train": "a3c88336fd735d67ce53eafd6e61450a40fc6cf4eee02c60df8acd75c7b26067",
    "pt_gsd-dev": "0d3b6c8518ad727a26476eb682f58d5dc2bbda0307270d2a7691eb6463a074e6",
    "pt_gsd-test": "0572d50de07593d662f7a1ff49490c7c3722612acac1d5c50916deb3d7b02a31",
    "pt_gsd-train": "c28bdc7ff8ddf03cba586062be0b041308da36bd82c321b437564d2b6c8664bb",
    "sk_snk-dev": "f3b4d37ac0c4baf08758aaa590f914c9dfbe3afbaa55b1a46c20caf52e11c2d4",
    "sk_snk-test": "ed843ed9dd26b22586fd7b550a807cf020320bb426c7225f4355195bc00caf3a",
    "sk_snk-train": "886953abbb9eab9d807af619a6a138903bac6a2892c92e611ed33289e6e7c91f",
    "sv_talbanken-dev": "536ce0737fbba16731ee3bcbde99e3f76dbf00c06aef75b2cb527b63b3e7bb3a",
    "sv_talbanken-test": "564fc2dbee1b52e17523021f3bb88c325b9b3845bbfa65705bd59119aa3e3981",
    "sv_talbanken-train": "1c147eee30f67999d3f2bd085f43d26e06893a40a7fb926f9416fab7088dce87",
}


EXTRA_TEST = {
    "es_ancora-test": "2a24316503a56e171f07b38cf2ec13c22e3b62a337c6dbf2d9d1a54ada2b012b",
    "fr_gsd-test": "f786c60a89fc7a711488a519c91e7d6ca5c9423178ba7edbf3c47198850119de",
}


def aggregate(folder, extra=False):
    selected = EXTRA_TEST if extra else FRESH
    seen = set()
    for part, pin in {**FILES, **NEW, **TRAIN, **FRESH, **(EXTRA_TEST if extra else {})}.items():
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
            if part in selected and (values := extract(rows)):
                domain, split = part.split("-")
                if split == "train":
                    stamp = sha256("\x1f".join(key).encode()).digest()
                    split = "pool" if int.from_bytes(stamp, "big") % 3 else "test"
                counts[(domain, split, *values)] += 1
        for values, count in sorted(counts.items()):
            yield (*values, count)


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("domain", "split", *BASE, *EXTRA, "order", "count"))
    writer.writerows(aggregate(Path(sys.argv[1]), "--extra" in sys.argv[2:]))
