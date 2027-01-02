"""Post-hoc stress of the weak cubic teaching task, prompted by seed 11806."""
import json
import numpy as np
from hkb import Language
from hkb.language import pretty
from hkb.temporal import rms
from hkb.theories import FIT
from .challenge import observation


def trial(seed, amplitude=1.45):
    lang = Language()
    studies = [lang.study(*observation(seed, k)[0], budget=200000, reuse=True)
               for k in range(8)]
    lang = lang.induce(studies)
    args, (x, y), _ = observation(seed, 11, amplitude=amplitude)
    d = lang.study(*args, budget=200000, reuse=True)
    row = dict(seed=seed, status=d.status, errors=d.errors, tested=d.tested)
    if d.status != "conditional":
        return row
    row.update(expression=pretty(lang.expand(d.expression)), coefficients=d.coefficients,
               original=rms(lang.predict(d, x)-y))
    # Each role traverses the same symmetric range. No range is used for fitting.
    grid = np.linspace(-1, 1, 257)
    row["ranges"] = []
    for span in (1., 1.35, 1.45, 1.6, 1.8, 2.):
        x = span*np.column_stack((np.repeat(grid, len(grid)), np.tile(grid, len(grid))))
        _, (_, truth), _ = observation(seed, 11, evaluation=x)
        prediction = lang.predict(d, x)
        row["ranges"].append(dict(span=span, rms=rms(prediction-truth),
                                  endpoint=[float(prediction[-1]), float(truth[-1])]))
    return row


def series(start, amplitude):
    rows = [trial(seed, amplitude) for seed in range(start, start+20)]
    accepted = [r for r in rows if r["status"] == "conditional"]
    summary = []
    for i, example in enumerate(accepted[0]["ranges"] if accepted else []):
        errors = [r["ranges"][i]["rms"] for r in accepted]
        summary.append(dict(span=example["span"], failed=sum(e > FIT for e in errors),
                            worst=max(errors), mean=float(np.mean(errors))))
    return dict(summary=summary, paired=rows, accepted=len(accepted),
                tested=sum(r["tested"] for r in rows),
                original=sum(r["original"] <= FIT for r in accepted))


def run():
    return dict(observed=series(11800, 1.45), base=series(11900, 1.45),
                wider=series(11900, 1.8))


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
