"""Registered U09 comparisons. The generator alone owns the scoring oracle."""
from collections import Counter
import json
import numpy as np
from hkb import CausalMemory, investigate_mechanism
from hkb.mechanism import Unresolved
from hkb.witness import Acquisition, inspect_sources
from .world import World, KINDS, SENSORS, FAILURES


def source_trial(seed, sensors):
    world = World(seed, sensors=sensors)
    result = {}
    for method in ("names", "metadata", "random", "orthogonal"):
        session = Acquisition(world.rig, world.read)
        report = inspect_sources(session, seed=seed, policy=method)
        pairs = set(report.pairs)
        result[method] = dict(status=report.status, rank=report.rank,
                              groups=len(report.groups), excluded=len(report.excluded),
                              hits=len(pairs & world.links), extra=len(pairs-world.links),
                              missed=len(world.links-pairs),
                              probes=sum(t[3] for t in session.trace))
    return result


def _score(decision, world):
    factual, actions, answer = world.test()
    unchanged = np.array(factual.target.ratio)-1
    personal = mean = unchanged
    if decision.accepted:
        memory = CausalMemory((decision,))
        try:
            outcome = memory.counterfactual(factual, actions)
            personal = np.array(outcome.predicted)/factual.target.base-1
            mean = np.array([decision.accepted.predict(a)[0] for a in actions])
        except Unresolved:
            # Unknown states incur the unchanged reading for the full batch.
            return dict(fallback=True, mae=[float(np.mean(abs(answer-unchanged)))]*3)
    return dict(fallback=not decision.accepted,
                mae=[float(np.mean(abs(answer-p))) for p in (unchanged, mean, personal)])


def _record(result, world):
    model = result.accepted
    paths = {(p.cause, p.via) for p in result.paths if p.passed}
    correct = bool(model and model.structure == world.truth and set(model.axes) == set(world.axes))
    return dict(status=result.status, exact=correct, wrong=bool(model and not correct),
                hits=len(paths & world.mediators), extra=len(paths-world.mediators),
                missed=len(world.mediators-paths), cost=result.exposures,
                rms=vars(result.transfer) if result.transfer else None)


def trial(seed):
    sources = {s: source_trial(seed, s) for s in SENSORS}
    worlds, controls = {}, {}
    for kind in KINDS:
        world = World(seed, kind, "combined")
        active = investigate_mechanism(world.rig, world.read, seed=seed)
        random = investigate_mechanism(world.rig, world.read, seed=seed, context="random")
        if active.exposures != random.exposures or active.candidate != random.candidate:
            raise ValueError("unpaired comparison")
        worlds[kind] = dict(active=_record(active, world), random=_record(random, world),
                            **_score(active, world))
    for fault in (*FAILURES, "ghost", "common", "gain", "pickup", "dead"):
        world = (World(seed, sensors=fault) if fault in SENSORS else World(seed, fault=fault))
        result = investigate_mechanism(world.rig, world.read, seed=seed)
        controls[fault] = _record(result, world)
    return dict(seed=seed, sources=sources, worlds=worlds, controls=controls)


def _stats(batch):
    result = {k: sum(r[k] for r in batch) for k in ("exact", "wrong", "hits", "extra", "missed", "cost")}
    return dict(**result, status=dict(Counter(r["status"] for r in batch)))


def summary(runs):
    worlds = [w for row in runs for w in row["worlds"].values()]
    by_kind = {k: {m: _stats([r["worlds"][k][m] for r in runs]) for m in ("active", "random")}
               for k in KINDS}
    controls = {k: _stats([r["controls"][k] for r in runs]) for k in runs[0]["controls"]}
    comparisons = {}
    for m in ("names", "metadata", "random", "orthogonal"):
        batch = [s[m] for row in runs for s in row["sources"].values()]
        identified = [r for r in batch if r["status"] != "unidentified"]
        comparisons[m] = dict(status=dict(Counter(r["status"] for r in batch)),
                              probes=sum(r["probes"] for r in batch),
                              **{k: sum(r[k] for r in identified) for k in ("hits", "extra", "missed")})
    return dict(active=_stats([w["active"] for w in worlds]),
                random=_stats([w["random"] for w in worlds]),
                fallback=sum(w["fallback"] for w in worlds),
                mae=np.mean([w["mae"] for w in worlds], axis=0).tolist(),
                by_kind=by_kind, controls=controls, sources=comparisons)


def run(start):
    rows = [trial(seed) for seed in range(start, start+20)]
    return dict(summary=summary(rows), paired=rows)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("start", type=int, choices=(9100, 9200))
    print(json.dumps(run(parser.parse_args().start), separators=(",", ":"), allow_nan=False))
