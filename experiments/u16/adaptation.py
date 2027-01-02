"""When should a short axis refuse a previously supported recurrence?"""
from .session import prepare, paired, replicate
from .study import summarize, paired_interval, save
from .worlds import World

STRATEGIES = ("local", "reuse", "adaptive")


def run():
    rows = []
    for seed in range(16500, 16520):
        for changed in (False, True):
            first = World(seed, "overlap")
            donor = paired(first, ("full",), seed)["full"]
            second = World(seed, "parallel", route=1, changed=changed)
            jobs = {}
            for k in STRATEGIES:
                if k == "local" or not donor.forecast:
                    jobs[k] = prepare(second)
                else:
                    # Use separate ledgers so duplicate forecasts remain sealed once per strategy.
                    book = type(donor.book)()
                    key = book.record(donor.ruling)
                    jobs[k] = prepare(second, k, book=book, donor=key)
            audits = second.audits()
            for session in jobs.values():
                replicate(session, audits, second.plan.future)
            initial = donor.score(first.reveal())
            target = second.reveal()
            runs = {k: job.score(target) for k, job in jobs.items()}
            rows.append(dict(seed=seed, changed=changed, donor=initial, runs=runs))
    summary = {}
    for flag in (False, True):
        group = [r for r in rows if r["changed"] == flag]
        summary[str(flag)] = {name: summarize([r["runs"][name] for r in group])
                              for name in STRATEGIES}
        summary[str(flag)]["delta"] = paired_interval(group, "adaptive", "reuse")
    return dict(summary=summary, paired=rows, readings_per_method=(548+236)*len(rows))


if __name__ == "__main__":
    save("adaptation", run())
