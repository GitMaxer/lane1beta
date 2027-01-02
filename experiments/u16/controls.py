"""Nonidentifiability, common bias and a break after the latest observation."""
from .worlds import World, FAULTS
from .study import summarize, save, NOISE
from .session import paired


def run():
    rows = []
    for seed in range(16100, 16112):
        worlds = {key: World(seed, "sum", NOISE, key) for key in FAULTS}
        jobs = {k: paired(world, ("full",), seed)["full"] for k, world in worlds.items()}
        stable, late = jobs["stable"], jobs["late"]
        if stable.ruling != late.ruling or stable.forecast != late.forecast:
            raise ValueError("the future influenced a decision")
        if stable.contest != jobs["shared"].contest:
            raise ValueError("instrument failure was visible before the bypass")
        results = {k: jobs[k].score(w.reveal()) for k, w in worlds.items()}
        rows.append(dict(seed=seed, runs=results))
    return dict(summary={k: summarize([r["runs"][k] for r in rows]) for k in FAULTS},
                paired=rows, readings=548*len(FAULTS)*len(rows))


if __name__ == "__main__":
    save("controls", run())
