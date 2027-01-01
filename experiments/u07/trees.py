"""Exploratory cross-validation on a pinned external CSV. One source, no admission."""
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import numpy as np
from hkb.discovery import discover
from hkb.measurement import NumericalLaw, Product
from hkb.panels import Panel
from .samples import cases

SHA = "7547a8a919872cf39d2e77db7a2945e1abe258e0c40e3f2482586103fa2f7948"


def run(path):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != SHA:
        raise ValueError("unexpected trees.csv bytes")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf8"))))
    d = np.array([float(r["Girth"])*.0254 for r in rows])  # diameter, inches
    h = np.array([float(r["Height"])*.3048 for r in rows])
    v = np.array([float(r["Volume"])*.3048**3 for r in rows])
    index = np.array([int(r["rownames"]) for r in rows])
    folds, errors, controls = [], [], []
    for fold in range(5):
        test = np.flatnonzero(index%5 == fold)
        train = np.flatnonzero(index%5 != fold)
        c = float(np.median(v[train]/d[train]**3))
        base = Product(c, "1", (("D", "m", 3),))
        law = NumericalLaw("volume", (), base, "V", "m3", 0., 2., (), ("trees",), str(fold))
        data = {"D": ("m", d, np.zeros_like(d)), "H": ("m", h, np.zeros_like(h)),
                "V": ("m3", v, .05*c*d**3)}  # illustrative scale, not reported sensor u
        source = "trees"
        opening = Panel(law, cases((law,), source, data, indices=train))
        choice = discover(opening).choose()
        masked = Panel(law, cases((law,), source, data, indices=test, hide="V"))
        pred = masked.predict(choice.proposal or law)
        err = abs(pred-v[test])
        control = abs(masked.base-v[test])
        errors.extend(err)
        controls.extend(control)
        op = choice.proposal.operator if choice.proposal else None
        folds.append(dict(fold=fold, n=len(test), status=choice.status, base=c,
                          formula=([c*op.intercept, [(c*p.coefficient, p.terms)
                                                    for p in op.components]] if op else None),
                          original=float(control.mean()), proposed=float(err.mean())))
    return dict(sha256=SHA, folds=folds, n=len(errors),
                mae_base=float(np.mean(controls)), mae_candidate=float(np.mean(errors)),
                improved=int(np.sum(np.array(errors)<controls)))


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1]), indent=2, allow_nan=False))
