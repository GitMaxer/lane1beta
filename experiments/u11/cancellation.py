"""Two known failures, followed by held-out curricula. Never pool the two."""
import json
from .grammar import summarize
from .transfer import curriculum


def run():
    paired = []
    for seed in (11510, 11518, *range(11700, 11720)):
        results = {}
        for method in ("base", "reuse", "wider", "both"):
            r = curriculum(seed, reuse=method in ("reuse", "both"),
                           wider=method in ("wider", "both"))
            results[method] = dict(tested=sum(t["tested"] for t in r["training"]),
                                   size=r["training"][1]["size"],
                                   hard=r["hard"]["second"], simple=r["simple"]["second"])
        paired.append(dict(seed=seed, setup=r["setup"], results=results))
    summary = {}
    for method in paired[0]["results"]:
        items = [r["results"][method] for r in paired[2:]]
        summary[method] = dict(training=sum(i["tested"] for i in items),
                               hard=summarize([i["hard"] for i in items]),
                               simple=summarize([i["simple"] for i in items]))
    return dict(summary=summary, known=paired[:2], new=paired[2:])


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
