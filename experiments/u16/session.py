"""Keep intervention selection, replication and hidden scoring in that order."""
from dataclasses import dataclass
import numpy as np
from hkb import TheoryBook, form_theories
from hkb.composition import label
from hkb.temporal import rms
from hkb.theory_book import crossing
from hkb.witness import Unresolved


@dataclass
class Session:
    book: TheoryBook
    log: dict
    contest: object = None
    ruling: object = None
    forecast: object = None
    sparse: tuple = ()

    @property
    def prediction(self):
        return self.forecast.predicted if self.forecast else self.sparse

    def score(self, hidden):
        event = crossing(hidden.outputs)
        if self.forecast:
            outcome = self.book.score(self.forecast, hidden)
            error = outcome.error
        else:
            values = self.sparse or (0.,)*len(hidden.outputs)
            error = rms(np.asarray(values)-hidden.outputs)
        predicted = crossing(self.prediction)
        passed = bool(self.prediction)
        hit = event is not None and predicted is not None and abs(predicted-event) <= 1
        return dict(self.log, issued=passed, success=passed and error <= .03, rms=error,
                    event=event, predicted=predicted, hit=hit)


def prepare(world, variant="full", *, random_seed=0, book=None, donor=None):
    """Stop before access to A, B and the test."""
    log = dict(state="pending", order=0, probes=[], survivors=[], errors=[])
    run = Session(book or TheoryBook(), log)
    axis, labels = world.opening()
    if variant == "sparse":
        x = np.asarray(labels.inputs)[:, 0]
        run.sparse = tuple(np.polynomial.polynomial.polyfit(x, labels.outputs, 4).tolist())
        return run
    try:
        if donor is not None:
            select = run.book.adapt if variant == "adaptive" else run.book.transfer
            current = select(donor, axis, labels)
        else:
            current = form_theories(axis, labels, variant="full" if variant == "random" else variant)
        run.contest = current
        log["order"] = len(getattr(current.symbol, "step", ()))
        rng = np.random.default_rng(random_seed) if variant == "random" else None
        for i in range(2):
            q = current.ask(world.plan.menu, rng=rng)
            current = current.answer(q, world.probe(q.point, i))
            run.contest = current
            log["probes"].append([*q.point, len(current.candidates)])
            if not current.candidates:
                raise Unresolved("all_refuted")
        log["survivors"] = list(map(label, current.candidates))
        if len(current.candidates) != 1:
            raise Unresolved("ambiguous")
    except Unresolved as exc:
        log["state"] = str(exc)
    return run


def replicate(run, audits, future):
    if run.log["state"] != "pending":
        return run
    if run.sparse:
        def evaluate(rows):
            x, y = np.array(rows).T
            return np.clip(np.polynomial.polynomial.polyval(x+y, run.sparse), -8., 8.)
        errors = [rms(evaluate(b.rows)-b.target.outputs) for b in audits]
        run.log.update(errors=errors, state="issued" if max(errors) <= .03 else "audit_failed")
        run.sparse = tuple(evaluate(future).tolist()) if max(errors) <= .03 else ()
        return run
    try:
        run.ruling = run.contest.audit(*audits)
        key = run.book.record(run.ruling)
        run.log["errors"] = run.ruling.errors
        if not run.ruling.passed:
            raise Unresolved("audit_failed")
        run.forecast = run.book.seal(key, future)
        run.log.update(state="issued")
    except Unresolved as exc:
        run.log["state"] = str(exc)
    return run


def paired(world, variants, random_seed):
    sessions = {v: prepare(world, v, random_seed=random_seed) for v in variants}
    audits = world.audits()
    for run in sessions.values():
        replicate(run, audits, world.plan.future)
    return sessions
