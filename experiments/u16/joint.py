"""Generate prospective forecasts only. No test reading is needed here."""
import json
from hkb import TheoryBook, TheoryDesign, build_theory
from hkb.composition import label
from hkb.witness import Unresolved
from .expansion import Coupled
from .frontier import Extended, search
from .novelty import Shuffled
from .session import replicate
from .study import NOISE, ROOT

CASES = ("sum", "difference", "parallel", "11", "12", "21", "22", "plain", "other", "late")
METHODS = ("previous", "known", "blind")


def create(seed, case):
    if case in ("sum", "difference", "parallel"):
        return Extended(seed, case, NOISE)
    if case == "late":
        return Extended(seed, "sum", NOISE, fault="late")
    return Coupled(seed, case)


def record(status, contest, forecast):
    return dict(status=status,
                probes=[] if contest is None else [list(t.question.point) for t in contest.trials],
                revised_at=0 if contest is None else contest.revised_at,
                formula=label(contest.candidates[0]) if forecast else None,
                predictions=list(forecast.predicted) if forecast else [])


def investigate(world, *, blind):
    meter = Shuffled(world, world.seed)
    axis, calibration = world.opening()
    samples = meter._samples(axis.rows, "axis")
    names = meter.names
    known = TheoryDesign(world.design.mode, tuple(zip(names[::2], names[1::2])), meter.target)
    small = tuple(p for p in world.grid if max(p) <= 20)
    menus = (small, small, world.grid, world.grid)

    def measure(point, number):
        if point not in menus[number]:
            raise ValueError("outside the experiment")
        return meter._samples([point], "probe"+str(number))

    result = build_theory(samples, meter.target, calibration, menus, measure,
                          design=None if blind else known)
    forecast = None
    status = result.status
    if status == "ready":
        panels = [(meter._samples(batch.rows, stage), batch.target)
                  for batch, stage in zip(world.audits(), ("A", "B"))]
        ruling = result.audit(*panels)
        status = "audit_failed"
        if ruling.passed:
            try:
                book = TheoryBook()
                forecast = book.seal(book.record(ruling), world.plan.future)
                status = "issued"
            except Unresolved as exc:
                status = str(exc)
    return record(status, result.contest, forecast)


def freeze(seed, case):
    world = create(seed, case)
    previous = search(world, "generate", expansion=True)
    replicate(previous, world.audits(), world.plan.future)
    runs = dict(previous=record(previous.log["state"], previous.contest, previous.forecast),
                known=investigate(world, blind=False), blind=investigate(world, blind=True))
    return dict(seed=seed, case=case, rows=list(map(list, world.plan.future)), runs=runs)


def run():
    rows = []
    for seed in range(16700, 16716):
        block = [freeze(seed, case) for case in CASES]
        if block[0]["runs"] != block[-1]["runs"]:
            raise ValueError("different pre-test decisions for identical observations")
        rows.extend(block)
    return dict(paired=rows)


if __name__ == "__main__":
    path = ROOT/"sealed.json"
    with path.open("x", encoding="utf-8") as out:
        out.write(json.dumps(run(), separators=(",", ":"), allow_nan=False)+"\n")
    print("Predictions written. No hidden target read.")
