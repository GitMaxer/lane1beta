"""One ledger per environment. No outcomes from the final table before locking."""
from collections import Counter
import numpy as np
from hkb.sampling import screen

TRAIN = 48+32+32+3*1024
COST = TRAIN+4+1024


def probe(review, offer, policy, seed):
    seen = []

    def read(i):
        if i in seen or len(seen) == 4:
            raise ValueError("invalid probe budget")
        seen.append(i)
        return offer.outputs[i]

    result = screen(review, offer.inputs, offer.source, read, policy=policy, seed=seed, local=False)
    if len(seen) != 4 or tuple(seen) != result.index:
        raise ValueError("wrong acquisition cost")
    return result


def outcome(seed, decisions, test):
    first = next(iter(decisions.values()))
    archive = first.decision.family.archive
    n = len(archive.events)
    outputs = {}
    if len(test.sample.outputs) != 1024:
        raise ValueError("incorrect hidden budget")
    for name, run in decisions.items():
        d = run.decision
        if d.family.archive.key != archive.key:
            raise ValueError("unpaired opening")
        report = d.transfer(test)
        states = [c.state for _, c in report.checks]
        s = report.performance
        outputs[name] = dict(status=run.status, alternatives=run.alternatives, indices=run.index,
                             admitted=len(d.children), confirmed=states.count("passed"),
                             false=states.count("failed"), short=states.count("insufficient"),
                             k=len(report.credited), applied=report.applied, fixed=s.fixed,
                             broken=s.broken, mse=s.rms_after**2)
    return dict(seed=seed, n=n, groups=len(first.decision.family.groups), cost=COST,
                parent_mse=s.rms_before**2, test_collisions=report.test_collisions, arms=outputs)


def summarize(rows):
    n = sum(r["n"] for r in rows)
    out = dict(worlds=len(rows), n=n, groups=sum(r["groups"] for r in rows),
               parent_rms=float(np.sqrt(np.mean([r["parent_mse"] for r in rows]))),
               cost=sum(r["cost"] for r in rows),
               test_collisions=sum(r["test_collisions"] for r in rows))
    for k in rows[0]["arms"]:
        obs = [r["arms"][k] for r in rows]
        m = {key: sum(r[key] for r in obs) for key in
             ("admitted", "confirmed", "false", "short", "k", "applied", "fixed", "broken")}
        m.update(refused=len(rows)-m["admitted"], rate=m["k"]/n if n else None,
                 coverage=m["applied"]/(1024*len(rows)),
                 status=dict(Counter(r["status"] for r in obs)),
                 rms=float(np.sqrt(np.mean([r["mse"] for r in obs]))))
        out[k] = m
    return out


def aggregate(paired, reference):
    summary = summarize(sum(paired.values(), []))
    by_case = {k: summarize(rows) for k, rows in paired.items()}
    blocks = list(zip(*paired.values()))
    if not all(len({r["seed"] for r in block}) == 1 for block in blocks):
        raise ValueError("misaligned seed blocks")
    rng = np.random.default_rng(140)
    draw = rng.integers(len(blocks), size=(4000, len(blocks)))
    n = np.asarray([sum(r["n"] for r in block) for block in blocks])[draw].sum(axis=1)
    rates = {}
    for method in blocks[0][0]["arms"]:
        count = np.asarray([sum(r["arms"][method]["k"] for r in block) for block in blocks])
        rates[method] = count[draw].sum(axis=1)/n
    intervals = {k: np.quantile(v-rates[reference], [.025, .975]).tolist()
                 for k, v in rates.items() if k != reference}
    return dict(summary=summary, by_case=by_case, reference=reference,
                paired_gain_intervals=intervals, paired=paired)
