"""Separate blind case pools from trusted labels. Older tests never enter this study."""
import csv
from hashlib import sha256
import numpy as np
from hkb.semantic import Query
from ..u03.growth import UD, build
from ..u04.worlds import ORIGINAL, FRESH
from .prepare import BASE, EXTRA, TRAIN

PIN = "32ec0eca1ae878abdf2dfda939ae46d126f2cd365b2c569ec4d7df01bf3ffbed"
TARGETS = ORIGINAL + FRESH


def panels(roles, core, classes, blocks, source, witness, targets, relation):
    # Every pool address is assigned after shuffling, including ties in the feature vector.
    labels = {}
    for domain, stage in sorted(blocks):
        if stage == "pool":
            rows = blocks[domain, stage]
            np.random.default_rng(5047).shuffle(rows)
            labels[domain] = tuple(classes[y] for x, y in rows)
            blocks[domain, stage] = [(x, None) for x, y in rows]
    study = build(roles, core, classes, blocks, source, witness, targets, relation)
    dev = {source: study.train, witness: study.witness,
           **{k: p[0] for k, p in study.destinations.items()}}
    pools = {k: study.train.view.extract(study.world, tuple(
        Query(k, f"{k}.pool.{i}", classes) for i in range(len(values))))
        for k, values in labels.items()}
    return study, dev, pools, labels


def blocks05(targets=TARGETS):
    blocks = {(part.split("-")[0], stage): [] for part in TRAIN for stage in ("dev", "pool")}
    blocks.update({(k, "test"): [] for k in targets})
    for path, pin in ((UD, "1042cd84daf8e93064d56ca75b438595f69ebc3ad6eed024ae8914409c963c26"),
                      (UD.with_name("ud04.csv"),
                       "2ecdab74013df33b165c462ca4a8fb4a87692717fa04c02a7089230f5589e66a"),
                      (UD.with_name("ud05.csv"), PIN)):
        if sha256(path.read_bytes()).hexdigest() != pin:
            raise ValueError("unexpected data")
        with path.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = tuple(r["part"].split("-")) if "part" in r else (r["domain"], r["split"])
                if key not in blocks or ("part" in r and key[1] != "dev"):
                    continue
                values = tuple(None if r[k] == "_" else r[k] for k in BASE+EXTRA)
                blocks[key].extend([(values, ("VO", "OV").index(r["order"]))]*int(r["count"]))
    return blocks


def corpora(targets=TARGETS):
    return panels(BASE+EXTRA, len(BASE), ("VO", "OV"), blocks05(targets), "es_ancora", "fr_gsd",
                  targets, "order")


def control(mode="true"):
    """A fixed parent with a rare child. Four examples short in each dev."""
    if mode not in ("true", "reversed", "absent", "mixed"):
        raise ValueError(mode)
    blocks = {}
    for domain, stage, n, rare in (("A", "dev", 200, 16), ("B", "dev", 120, 4),
                                   ("C", "dev", 120, 4), ("B", "pool", 160, 12),
                                   ("C", "pool", 160, 12), ("C", "test", 120, 12)):
        rows = []
        if mode == "absent" and stage == "pool":
            rare = 0
        for j in range(n):
            a = j < n//2
            # The rare attribute also occurs without the parent.
            b = j < rare or n//2 <= j < n//2 + n//4
            y = int(a and not b)
            if domain != "A" and a and b and (
                    mode == "reversed" or (mode == "mixed" and j % 2)):
                y = 1
            rows.append(((j % 2, int(a), int(b)), y))
        blocks[domain, stage] = rows
    return panels(("u", "a", "b"), 1, ("no", "yes"), blocks, "A", "B", ("C",), "response")
