"""Non-overlapping diagnostic settings. No read of any forecast location."""
import numpy as np
from hkb import LiveMonitor, Sample, Source
from hkb.continuity import hypotheses


def menus(seed):
    points = [(x, y) for x in range(32, 64) for y in range(32, 64)]
    ids = np.random.default_rng([seed, 1419]).choice(len(points), 256, replace=False)
    return tuple(tuple(points[j] for j in block) for block in ids.reshape(4, 64))


def commit(book, key, path, seed, measure):
    plans = menus(seed)
    frozen = hypotheses(book.active(key), path)[1][:, 0].tolist()
    record = {"frozen": dict(prediction=frozen, choices=["base"]*4, log=[])}
    for policy in ("before", "live"):
        monitor = LiveMonitor(book, key, path)

        def observe(block, meter, point):
            tick = block if policy == "live" else -1
            if point in path:
                raise ValueError("control hit a test setting")
            y = measure(tick, meter, point)
            source = Source(f"check.{block}.{meter}", (f"route.{block}.{meter}",))
            return Sample.read(source, [point], [y], mode=monitor.mode)

        if policy == "before":
            monitor.advance(0, 32, sum(plans, ()), observe, count=12)
        else:
            for i, menu in enumerate(plans):
                monitor.advance(i, 8, menu, observe)
        trace = monitor.history
        record[policy] = dict(prediction=[y for d in trace for y in d.prediction],
                              choices=[d.selected for d in trace for _ in range(len(d.rows)//8)],
                              log=[dict(points=d.controls, readings=d.readings,
                                        votes=d.agreements, alternatives=d.regimes) for d in trace])
    return record
