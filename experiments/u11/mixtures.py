"""Signal generators are independent of the lagged covariance estimator."""
from collections import Counter
import json
from itertools import permutations
import numpy as np
from hkb.separation import investigate_series, START
from hkb.temporal import rms

TRAIN, AUDIT, TEST = 8192, 2048, 2048
CUT = TRAIN+2*AUDIT
CASES = ("two", "three", "second_lag", "identical", "shift", "future", "four")
METHODS = ("one", "pca", "lag1", "joint")


def data(seed, case):
    rng = np.random.default_rng(seed)
    poles = {"three": [-.64, .09, .76], "four": [-.7, -.21, .29, .78],
             "identical": [.52, .52]}.get(case, [-.62, .68])
    k = len(poles)
    n = CUT+TEST
    sources = []
    for pole in poles:
        impulse = np.zeros(192)
        stride = 2 if case == "second_lag" else 1
        impulse[stride*np.arange(96)] = pole**np.arange(96)
        z = np.convolve(rng.normal(size=n+256), impulse, "valid")[:n]
        sources.append(z*np.sqrt(1-pole**2))
    truth = np.stack(sources, axis=1)
    left = np.linalg.qr(rng.normal(size=(6, k)))[0]
    right = np.linalg.qr(rng.normal(size=(k, k)))[0]
    mix = right@np.diag(np.linspace(.6, 1.4, k))@left.T
    aux = truth@mix+rng.normal(0, .002, (n, 6))
    if case == "shift":
        aux[TRAIN:] = aux[TRAIN:, ::-1]
    lags = rng.permutation([1, 2, 3, 4])[:k]
    powers = rng.permutation([1, 2, 1, 2][:k])
    terms = list(zip(lags.tolist(), powers.tolist()))
    weights = rng.uniform(.65, 1., k)*rng.choice([-1., 1.], k)
    y = rng.normal(0, .006, n)
    for i, (lag, degree) in enumerate(terms):
        if case == "future":
            y[:-lag] += weights[i]*truth[lag:, i]**degree
        else:
            y[lag:] += weights[i]*truth[:-lag, i]**degree
    return aux, y, truth, terms


def trial(seed, case):
    x, y, truth, terms = data(seed, case)
    results = {}
    for method in METHODS:
        d = investigate_series(x[:CUT], y[:CUT], train=TRAIN, audit=AUDIT, method=method)
        item = dict(status=d.status, errors=d.errors, exact=False, corr=None, relative=None)
        if d.directions:
            z = d.directions.project(x[CUT:])
            k = z.shape[1]
            if k == len(terms):
                corr = abs(np.corrcoef(np.column_stack((z, truth[CUT:])).T)[:k, k:])
                def quality(p):
                    return min(corr[j, i] for j, i in enumerate(p))
                aligned = max(permutations(range(k)), key=quality)
                item["corr"] = float(quality(aligned))
                if d.status == "predictive":
                    item["exact"] = (item["corr"] >= .95 and
                                     d.candidate.terms == tuple(terms[i] for i in aligned))
        if d.status == "predictive":
            pred = d.predict(x[CUT-START:])
            item["relative"] = rms(pred-y[CUT:])/float(y[CUT:].std())
        results[method] = item
    return dict(seed=seed, results=results)


def run():
    paired, summary = {}, {}
    for case in CASES:
        rows = [trial(seed, case) for seed in range(11400, 11420)]
        paired[case], summary[case] = rows, {}
        for m in METHODS:
            items = [r["results"][m] for r in rows]
            errors = [r["relative"] for r in items if r["relative"] is not None]
            scores = [r["corr"] for r in items if r["corr"] is not None]
            summary[case][m] = dict(status=dict(Counter(r["status"] for r in items)),
                                    exact=sum(r["exact"] for r in items),
                                    recovered=sum(s >= .95 for s in scores),
                                    min_corr=min(scores, default=None),
                                    mean_error=float(np.mean(errors)) if errors else None)
    return dict(summary=summary, paired=paired)


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
