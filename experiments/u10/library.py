"""One fixed three-entry library, never selected by the hidden target operator."""
from collections import Counter
import json
import numpy as np
from hkb import TemporalMemory, inquire_dynamics
from hkb.core import digest
from .reform import DisagreementLab
from .succession import Successor, OPS


def build():
    memory = TemporalMemory()
    for seed, op in enumerate(OPS, start=10800):
        w = DisagreementLab(seed, op)
        memory = memory.learn(w.schedule, w.read, seed=seed)
        if not w.correct(memory.history[-1]):
            raise ValueError("unavailable source definition")
    return memory


def counts(d):
    trials = ((d.search.trials if d.search else ()) +
              (d.reconsidered.trials if d.reconsidered else ()))
    return dict(cost=sum(r[3] for r in d.trace), fits=sum(n for _, n, _ in trials),
                screens=sum(n for kind, n, _ in trials if kind == "relaxed_bound"))


def trial(memory, seed, shape):
    w = Successor(seed, shape)
    args = w.schedule, w.read
    old = memory.learn(*args, seed=seed, transfer=True)
    fast = memory.learn(*args, seed=seed, transfer=True, screened=True)
    exhaustive = inquire_dynamics(*args, seed=seed, reform="exhaustive")
    versions = dict(full=exhaustive, library=old.history[-1], screened=fast.history[-1])
    # Only the negative control knows which definition to withdraw in advance.
    sources = {d.accepted.concept.operation: d.rig.sources[0].name for d in memory.history}
    missing = memory.without(sources[shape]).learn(*args, seed=seed, transfer=True, screened=True)
    versions["missing"] = missing.history[-1]
    # Exploratory control added after the initial three-way comparison.
    versions["screened_full"] = inquire_dynamics(*args, seed=seed, reform="screened_full")
    x, y = w.hidden()
    rows = {}
    for method, d in versions.items():
        pred = d.forecast(x) if d.accepted else np.zeros_like(y)
        rows[method] = dict(status=d.status, exact=w.correct(d), **counts(d),
                            mae=float(np.mean(abs(pred-y))),
                            paired=d.trace == exhaustive.trace,
                            chosen=[d.question, d.new_questions] ==
                                   [exhaustive.question, exhaustive.new_questions])
    # Structural identity includes orientation, factor bindings and the selected pole.
    def structure(d):
        return (d.status, tuple((m.core, m.concept) for m in d.survivors))

    def withdrawals(mem):
        return [mem.without(sources[shape]).resolve(w.rig) is None,
                sum(mem.without(v).resolve(w.rig) is not None
                    for k, v in sources.items() if k != shape)]

    return dict(seed=seed, shape=shape, results=rows,
                same=all(structure(versions[m]) == structure(exhaustive)
                         for m in ("library", "screened", "screened_full")),
                withdrawals=[withdrawals(mem) for mem in (old, fast)],
                trace=digest([d.key for d in versions.values()]))


def run():
    memory = build()
    rows = [trial(memory, seed, shape) for seed in range(10700, 10720) for shape in OPS]
    summary = {}
    for name in rows[0]["results"]:
        batch = [r["results"][name] for r in rows]
        summary[name] = dict(status=dict(Counter(r["status"] for r in batch)),
                             exact=sum(r["exact"] for r in batch),
                             wrong=sum(r["status"] == "conditional" and not r["exact"]
                                       for r in batch),
                             mae=float(np.mean([r["mae"] for r in batch])),
                             **{k: sum(r[k] for r in batch)
                                for k in ("cost", "fits", "screens", "paired", "chosen")})
    withdrawals = {}
    for i, method in enumerate(("library", "screened")):
        admitted = [r for r in rows if r["results"][method]["status"] == "conditional"]
        withdrawals[method] = dict(admitted=len(admitted),
                                   blocked=sum(r["withdrawals"][i][0] for r in admitted),
                                   retained=sum(r["withdrawals"][i][1] for r in admitted))
    return dict(sources=[counts(d) for d in memory.history], summary=summary,
                same=sum(r["same"] for r in rows), withdrawals=withdrawals, paired=rows)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
