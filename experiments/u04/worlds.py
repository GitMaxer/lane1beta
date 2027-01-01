"""Replayed panels, fresh treebanks and controlled exception structures."""
import csv
from hashlib import sha256
import numpy as np
from ..u03.prepare import BASE, EXTRA, FILES
from ..u03.growth import build, UD, Study
from .prepare import NEW

SEEDS = (4013, 4051, 4093)
SCENARIOS = ("nested", "overlap", "noise", "shift", "bad_witness")
ORIGINAL = ("ro_rrt", "pt_bosque", "en_ewt")
FRESH = ("es_gsd", "ca_ancora", "de_gsd", "ru_gsd")


def corpora():
    blocks = {tuple(k.split("-")): [] for k in (*FILES, *NEW)}
    for path, pin in ((UD, "1042cd84daf8e93064d56ca75b438595f69ebc3ad6eed024ae8914409c963c26"),
                      (UD.with_name("ud04.csv"),
                       "2ecdab74013df33b165c462ca4a8fb4a87692717fa04c02a7089230f5589e66a")):
        if sha256(path.read_bytes()).hexdigest() != pin:
            raise ValueError("unexpected data")
        with path.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                values = tuple(None if r[k] == "_" else r[k] for k in BASE+EXTRA)
                key = tuple(r["part"].split("-"))
                blocks[key].extend([(values, ("VO", "OV").index(r["order"]))]*int(r["count"]))
    return build(BASE+EXTRA, len(BASE), ("VO", "OV"), blocks, "es_ancora", "fr_gsd",
                 ORIGINAL+FRESH, "order")


def synthetic(seed, case="nested"):
    if case not in SCENARIOS:
        raise ValueError(case)
    names = ("u", "v", "a", "b", "c", "w", "x", "y", "z")
    blocks = {}
    rng = np.random.default_rng(seed)
    for i, (domain, stage, n) in enumerate((
            ("A", "dev", 400), ("B", "dev", 200), ("C", "dev", 200), ("C", "test", 200))):
        rates = np.full(9, .5)
        rates[2:5] = (.26, .26, .5) if case == "overlap" else (.46, .40, .32)
        x = rng.random((n, 9)) < rates
        a, b, c = x[:, 2:5].T
        if case == "overlap":
            y = a ^ b
        elif case == "shift" and domain == "C":
            y = a & ~b
        else:
            y = a & (~b | c)
        if case == "noise" or case == "bad_witness" and domain == "B":
            y = np.random.default_rng(seed*10+i).permutation(y)
        blocks[domain, stage] = list(zip(x.astype(int), y.astype(int)))
    return build(names, 2, ("no", "yes"), blocks, "A", "B", ("C",), "response")


def hide_local(study):
    """Delete local labels from the map before fitting any budget-limited reader."""
    hidden = [f.key for f in study.world.facts if f.scope in study.destinations and
              f.role == study.train.view.relation]
    world = study.world.revise(retract=hidden)

    def transfer(panel, training=False):
        return panel.view.extract(world, panel.queries, training=training)

    layers = {key: (transfer(dev), transfer(test))
              for key, (dev, test) in study.destinations.items()}
    return Study(world, transfer(study.train, True), transfer(study.witness, True),
                 layers, {}, study.core)
