"""Recover by repeating a measurement with new errors, not by renaming it."""
import numpy as np
from hkb import Source, pool_readings
from hkb.experimental import Gap
from .study import research, score, summarize, save, interval
from .worlds import Circuit

SEEDS = range(18700, 18712)
METHODS = ("single", "independent", "copied")


class Repeated(Circuit):
    def __init__(self, seed, case, method):
        super().__init__(seed, case, noise=0.)
        self.method, self.used = method, 0
        points = np.random.default_rng([seed, 87]).uniform(-1., 1., (96, 2))
        self.menu = tuple(map(tuple, points.tolist()))

    def survey(self, rows, stage):
        baseline = super().survey(rows, stage)
        count = 1 if self.method == "single" else 16
        self.used += 12*len(rows)*count
        clean = np.asarray(baseline.views)
        batches = []
        for i in range(count):
            trial = 0 if self.method == "copied" else i
            rng = np.random.default_rng([self.seed, 90, *stage.encode(), trial])
            values = clean + rng.normal(0., .0003, clean.shape)
            sources = tuple(Source(f"{s.name}.{i}", (f"{s.lineage[0]}.{trial}",))
                            for s in baseline.sources)
            batches.append(self.setup.read(rows, sources, values))
        return pool_readings(batches)


def run():
    paired, summary = [], {}
    for seed in SEEDS:
        for case in ("cascade", "ring", "coupled"):
            sessions = {}
            for method in METHODS:
                lab = Repeated(seed, case, method)
                try:
                    log, version = research(lab, repair=True)
                except Gap as gap:
                    log, version = dict(state=str(gap), request=gap.request, questions=0), None
                sessions[method] = dict(log, readings=lab.used), version
            paired.append(dict(seed=seed, case=case, truth=lab.edges, runs=score(lab, sessions)))
    for k in METHODS:
        logs = [r["runs"][k] for r in paired]
        summary[k] = dict(summarize(logs), readings=sum(r["readings"] for r in logs),
                          test=12*72*len(logs))
    delta = interval([np.mean([int(r["runs"]["independent"]["success"])
                               -int(r["runs"]["single"]["success"])
                               for r in paired if r["seed"] == seed]) for seed in SEEDS])
    return dict(paired=paired, summary=summary, delta=delta)


if __name__ == "__main__":
    save("replication", run())
