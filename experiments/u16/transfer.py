"""Transfer only the discovered step, then estimate a fresh state and readout."""
from hkb.witness import Unresolved
from .worlds import World
from .session import Session, paired, prepare, replicate
from .study import save, summarize, paired_interval


def run():
    rows = []
    for seed in range(16200, 16220):
        for changed in (False, True):
            first = World(seed, "overlap")
            donor = paired(first, ("full",), seed)["full"]
            second = World(seed, "parallel", route=1, changed=changed)
            local = prepare(second)
            if donor.forecast:
                reused = prepare(second, book=donor.book, donor=donor.forecast.theory)
            else:
                reused = Session(donor.book, dict(state="no_donor"))
            audits = second.audits()
            jobs = {"local": local, "reuse": reused}
            for session in jobs.values():
                replicate(session, audits, second.plan.future)
            initial = donor.score(first.reveal())
            target = second.reveal()
            runs = {k: job.score(target) for k, job in jobs.items()}
            retired = donor.book.withdraw(first.source("axis", 0).lineage[0])
            if reused.forecast:
                try:
                    donor.book.active(reused.forecast.theory)
                except Unresolved:
                    pass
                else:
                    raise ValueError("withdrawal missed a descendant")
            rows.append(dict(seed=seed, changed=changed, donor=initial, runs=runs,
                             withdrawn=len(retired)))
    summary = {}
    for flag in (False, True):
        group = [r for r in rows if r["changed"] == flag]
        summary[str(flag)] = {name: summarize([r["runs"][name] for r in group])
                              for name in ("local", "reuse")}
        summary[str(flag)]["delta"] = paired_interval(group, "reuse", "local")
    return dict(summary=summary, paired=rows, readings_per_method=(548+236)*len(rows))


if __name__ == "__main__":
    save("transfer", run())
