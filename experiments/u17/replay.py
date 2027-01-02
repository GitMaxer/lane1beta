"""Diagnostic continuation of the stable and late twins pinned by U16."""
import json
import numpy as np
from hkb import TheoryBook, form_theories, assemble_laws
from hkb.temporal import rms
from ..u16.joint import create
from ..u16.novelty import Shuffled
from ..u16.study import ROOT as PRIOR
from .chronology import commit
from .study import save


def run():
    archive = json.loads((PRIOR/"sealed.json").read_text())["paired"]
    observed = json.loads((PRIOR/"joint.json").read_text())["paired"]
    reports = []
    for row, test in zip(archive, observed, strict=True):
        if row["case"] not in ("sum", "late"):
            continue
        seed, case = row["seed"], row["case"]
        if (seed, case) != (test["seed"], test["case"]):
            raise ValueError("unaligned archive")
        lab = create(seed, case)
        meter = Shuffled(lab, seed)
        contest = form_theories(*meter.opening())
        old = row["runs"]["blind"]
        for i, point in enumerate(old["probes"]):
            q = contest.ask([point])
            samples = meter._samples([point], "probe"+str(i))
            contest = contest.answer(q, assemble_laws(meter.mapping, samples))
        book = TheoryBook()
        key = book.record(contest.audit(*meter.audits()))

        def measure(tick, channel, point):
            stage = "test" if tick >= 0 else "A"
            return float(lab._draw([point], stage, target=True)[0])

        decisions = commit(book, key, lab.plan.future, seed, measure)
        if not np.allclose(old["predictions"], decisions["frozen"]["prediction"], atol=1e-8, rtol=0):
            raise ValueError("could not reproduce the original forecast")
        for record in decisions.values():
            error = np.asarray(record["prediction"])-test["observed"]
            record.update(rms=rms(error), misses=int(np.sum(abs(error) > .03)))
        reports.append(dict(seed=seed, case=case, runs=decisions))
    summary = {}
    for case in ("sum", "late"):
        summary[case] = {}
        for method in ("frozen", "before", "live"):
            selected = [r["runs"][method] for r in reports if r["case"] == case]
            summary[case][method] = dict(success=sum(r["rms"] <= .03 for r in selected),
                rms=rms([r["rms"] for r in selected]), misses=sum(r["misses"] for r in selected))
    return dict(paired=reports, summary=summary)


if __name__ == "__main__":
    save("replay", run())
