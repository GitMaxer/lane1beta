"""Leave-one-head-out transfer across four noisy laws, plus three controls."""
import json
import numpy as np
from hkb.latent import Joint, infer_coordinate
from hkb.measurement import NumericalLaw, Product
from .samples import cases

LAWS = tuple(NumericalLaw("response"+str(i), (), Product(float(i+1), "1", (("drive", "1", 1),)),
                          "s"+str(i), "1", 0., 2., (), ("source-model",), "1") for i in range(4))
KINDS = ("common", "independent", "shift", "instrument")


def simulate(kind, seed):
    rng = np.random.default_rng(seed)
    for part, n in (("train", 64), ("a", 32), ("b", 32), ("test", 64)):
        lineage = ({l.head: (f"reference.{seed}.{part}",) for l in LAWS}
                   if kind == "instrument" else {})
        drive = rng.uniform(.7, 1.3, n)
        latent = rng.uniform(-.18, .18, (4, n))
        if kind != "independent":
            latent[1:] = latent[0]
        if kind == "shift" and part in ("b", "test"):
            latent[0] *= -1
        data = {"drive": ("1", drive, np.zeros(n))}
        for i, (law, loading) in enumerate(zip(LAWS, (1., -.9, 1., .8))):
            base = (i+1)*drive
            u = .015*base
            data[law.head] = ("1", base*(1+loading*latent[i])+u*rng.normal(size=n), u)
        hidden = LAWS[0].head if part == "test" else None
        batch = cases(LAWS, f"{kind}.{seed}.{part}", data, hide=hidden, lineage=lineage)
        yield Joint(LAWS, batch), data[LAWS[0].head][1]


def trial(kind, seed):
    stream = simulate(kind, seed)
    train, _ = next(stream)
    candidates = {m: infer_coordinate(train, single=m=="single") for m in ("single", "shared")}
    (a, _), (b, _) = next(stream), next(stream)
    fits = {m: f.audit(a, b) for m, f in candidates.items()}
    test, observed = next(stream)
    predictions = {"base": np.array(test.target.base)}
    predictions.update({m: f.predict(test) for m, f in fits.items()})
    return dict(fraction=candidates["shared"].fraction,
                status={m: f.status for m, f in fits.items()},
                mae={m: float(np.mean(abs(p-observed)/test.target.base))
                     for m, p in predictions.items()})


def run():
    rows = {k: [trial(k, seed) for seed in range(7200, 7220)] for k in KINDS}
    summary = {}
    for k, batch in rows.items():
        summary[k] = dict(fraction=float(np.mean([r["fraction"] for r in batch])),
                          admitted={m: sum(r["status"][m]=="conditional" for r in batch)
                                    for m in ("single", "shared")},
                          mae={m: float(np.mean([r["mae"][m] for r in batch]))
                               for m in ("base", "single", "shared")})
    return dict(summary=summary, paired=rows)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
