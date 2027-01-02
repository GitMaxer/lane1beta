"""One blind reconstruction, two falsification attempts and a new extreme."""
from dataclasses import replace
from hkb import TheoryBook, form_theories
from hkb.composition import label
from .novelty import Shuffled
from .study import NOISE
from .worlds import World


def example():
    world = World(16613, "sum", NOISE)
    world.plan = replace(world.plan, menu=tuple(p for p in world.plan.menu if min(p)))
    meters = Shuffled(world, world.seed)
    opening, labels = meters.opening()
    contest = form_theories(opening, labels)
    for i in range(2):
        question = contest.ask(meters.plan.menu)
        contest = contest.answer(question, meters.probe(question.point, i))
    ruling = contest.audit(*meters.audits())
    book = TheoryBook()
    forecast = book.seal(book.record(ruling), meters.plan.future)
    location = forecast.first_exceedance()
    hidden = world.reveal()
    result = book.score(forecast, hidden)
    actual = next(i for i, y in enumerate(hidden.outputs) if abs(y) > 1.25*ruling.peak)
    if not meters.correct() or location != actual or result.error > .03:
        raise ValueError("unexpected demonstration outcome")
    return contest, ruling, forecast, hidden, result


if __name__ == "__main__":
    contest, ruling, forecast, hidden, result = example()
    print("Pairs", contest.design.pairs)
    print("Step", tuple(round(c, 6) for c in contest.symbol.step))
    for trial in contest.trials:
        print(trial.question.point, "survivors", len(trial.question.predictions)-len(trial.eliminated))
    print("Formula", label(contest.candidates[0]))
    print("Largest audit RMS", max(map(max, ruling.errors)))
    print("Historical peak", ruling.peak, "threshold", ruling.peak*1.25)
    k = forecast.first_exceedance()
    print("First excess", k, forecast.rows[k], "forecast", forecast.predicted[k],
          "observed", hidden.outputs[k])
    print("Future RMS", result.error)
