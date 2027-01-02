"""Blind matching, joint-only controls and forecasts above all previous readings."""
from dataclasses import replace
import numpy as np
from hkb import Sample, Source, group_laws, assemble_laws, TheoryBook
from hkb.witness import Unresolved
from .session import Session, prepare, replicate
from .study import summarize, paired_interval, save, NOISE
from .worlds import MECHANISMS, World

METHODS = ("known", "blind", "random")


class Shuffled:
    """Simulated individual meters. IDs do not disclose the pairs."""
    def __init__(self, base, seed):
        self.base = base
        self.plan = base.plan
        permutation = np.random.default_rng([seed, 222]).permutation(6)
        self.names = tuple("reading-"+str(i) for i in permutation)
        self.target = base.design.target
        self.mapping = None

    def _samples(self, rows, stage):
        # The simulator shares physical nuisance variables, but every output
        # has its own meter and independent measurement noise in this study.
        values = np.column_stack(self.base._draw(rows, stage))
        return {name: Sample.read(Source(stage+"-"+name), rows, values[:, self.names.index(name)],
                                  mode=self.base.design.mode) for name in sorted(self.names)}

    def opening(self):
        axis, calibration = self.base.opening()
        samples = self._samples(axis.rows, "axis")
        self.mapping = group_laws(samples, self.target)
        return assemble_laws(self.mapping, samples), calibration

    def probe(self, point, number):
        if point not in self.plan.menu:
            raise ValueError("unavailable")
        return assemble_laws(self.mapping, self._samples([point], "probe"+str(number)))

    def audits(self):
        return tuple(assemble_laws(self.mapping, self._samples(a.rows, name), a.target)
                     for name, a in zip(("A", "B"), self.base.audits()))

    def correct(self):
        expected = {frozenset(self.names[i:i+2]) for i in range(0, 6, 2)}
        return self.mapping is not None and set(map(frozenset, self.mapping.pairs)) == expected


def experiment(seed, mechanism):
    world = World(seed, mechanism, NOISE)
    world.plan = replace(world.plan, menu=tuple(p for p in world.plan.menu if min(p)))
    shuffled = Shuffled(world, seed)
    jobs = {"known": prepare(world), "random": prepare(world, "random", random_seed=seed)}
    try:
        jobs["blind"] = prepare(shuffled)
    except Unresolved as exc:
        jobs["blind"] = Session(TheoryBook(), dict(state=str(exc)))
    audits = world.audits()
    peak = max(abs(v) for sample in (world.opening()[1], *(a.target for a in audits))
               for v in sample.outputs)
    predicted = {}
    for key, job in jobs.items():
        if key == "blind" and shuffled.mapping is None:
            predicted[key] = None
            continue
        replicate(job, shuffled.audits() if key == "blind" else audits, world.plan.future)
        if job.forecast and job.forecast.observed_peak != peak:
            raise ValueError("unexpected historical threshold")
        predicted[key] = job.forecast.first_exceedance() if job.forecast else None
    hidden = world.reveal()
    event = next((i for i, y in enumerate(hidden.outputs) if abs(y) > 1.25*peak), None)
    runs = {}
    for key, job in jobs.items():
        forecast = predicted[key]
        match = (event is not None and forecast is not None and abs(event-forecast) <= 1)
        runs[key] = dict(job.score(hidden), exceeds=forecast, located=match)
    return dict(seed=seed, mechanism=mechanism, grouping=shuffled.correct(),
                threshold=1.25*peak, first=event, runs=runs)


def run():
    rows = [experiment(seed, m) for seed in range(16600, 16620) for m in MECHANISMS]
    summary = {}
    for key in METHODS:
        records = [r["runs"][key] for r in rows]
        summary[key] = dict(summarize(records),
            new_peaks=sum(r["first"] is not None for r in rows),
            located=sum(r["located"] for r in records),
            false_alarms=sum(r["first"] is None and r["runs"][key]["exceeds"] is not None for r in rows),
            missed=sum(r["first"] is not None and not r["runs"][key]["located"] for r in rows),
            confirmed_absence=sum(r["first"] is None and r["runs"][key]["issued"] and
                                  r["runs"][key]["exceeds"] is None for r in rows))
    return dict(summary=summary, correct_grouping=sum(r["grouping"] for r in rows),
                delta=paired_interval(rows, "blind", "random"), paired=rows)


if __name__ == "__main__":
    save("novelty", run())
