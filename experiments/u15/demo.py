"""Two frozen histories on one unseen world, then a late reversal and recovery."""
from hkb import ExperienceBook, select_strategy
from .worlds import Field, experience
from .drift import start, block


def example():
    a, b, c = [experience(i, "flat") for i in (15002, 15010, 15026)]
    first = ExperienceBook((a,))
    pair = first.append(b)
    updated = pair.append(c)
    w = Field(15100, "flat")
    archive, selection = w.archive(), w.selection()
    strategies = tuple(select_strategy(book.plan(archive, selection), history=book)
                       for book in (pair, updated))
    audits, menu = (w.block(1), w.block(2)), w.block(3).sample
    locked = tuple(p.run(audits, menu.inputs, menu.source, menu.outputs.__getitem__, seed=15109)
                   for p in strategies)
    return w, first, pair, updated, strategies, locked


def main():
    w, first, pair, updated, strategies, locked = example()
    print("Independent witnesses 1 then 2", first.recipes, pair.recipes)
    print("New experiment losses for the four probing policies", updated.episodes[-1].losses[-4:])
    test = w.block(4)
    for strategy, d in zip(strategies, locked):
        print("Chosen action", strategy.action, "probes", d.index, "status", d.status)
        result = d.decision.transfer(test)
        print("Credited", len(result.credited), "of", len(strategy.family.archive.events))
        print("Held out", result.performance)
    print("After withdrawal from original pair", pair.without("lab15002.a").recipes)
    lab, monitor = start(15200)
    for step in range(8):
        s = block(lab, step, "recovery", False)[0].sample
        monitor = monitor.observe(step, s.inputs, s.source, s.outputs.__getitem__)
        print(step, monitor.windows[-1].status, monitor.factor("confirm"))


if __name__ == "__main__":
    main()
