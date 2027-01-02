"""One-way transfer to unseen makes and a later year. No certification."""
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import numpy as np
from hkb.validity import Sample, Chart
from hkb.witness import Source

SHA = "bf9c69357af880a870922bfa2156cbae6b2859a924cdcea6a837a8706c86f757"


def run(path):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != SHA:
        raise ValueError("unexpected external data")
    records = list(csv.DictReader(io.StringIO(raw.decode("utf8"))))
    make = np.array([r["manufacturer"] for r in records])
    year = np.array([int(r["year"]) for r in records])
    x = np.array([[float(r["displ"]), int(r["cyl"])] for r in records])
    y = np.array([float(r["hwy"]) for r in records])
    rows = {}
    for name in sorted(set(make[year == 2008].tolist())):
        train = (year == 1999) & (make != name)
        test = (year == 2008) & (make == name)
        a, b = x[train], x[test]
        coef = np.linalg.lstsq(np.column_stack((np.ones(len(a)), a)), y[train], rcond=None)[0]

        def predict(data):
            return coef[0]+data@coef[1:]
        opening = Sample.read(Source("mpg"), a, y[train], ("L", "1"), "highway")
        chart = Chart.fit("mpg-excluding-"+name, (opening,), predict, 5.)
        view = chart.inspect(b, units=opening.units, mode=opening.mode)
        offered = dict(all=np.ones(len(b), bool), box=((b >= a.min(0)) & (b <= a.max(0))).all(1),
                       density=view.density >= 3, chart=view.accepted)
        err = predict(b)-y[test]
        rows[name] = {m: (int(mask.sum()), int(sum(abs(err[mask]) > 5.)), float(err[mask]@err[mask]))
                      for m, mask in offered.items()}
    summary = {}
    for m in offered:
        n, wrong, squares = (sum(col) for col in zip(*(row[m] for row in rows.values())))
        summary[m] = dict(issued=n, wrong=wrong, rms=float(np.sqrt(squares/n)) if n else None)
    return dict(sha256=SHA, test=int(sum(year == 2008)), summary=summary, by_make=rows)


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1]), allow_nan=False, separators=(",", ":")))
