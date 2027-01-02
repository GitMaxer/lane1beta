"""Replay the published decisions, then and only then read the hidden meter."""
from hashlib import sha256
import json
import numpy as np
from hkb.temporal import rms
from ..verify import check
from .prospective import environment, run as forecast, METHODS, CASES, STEPS, SEEDS
from .study import ROOT, interval, save
from .worlds import Circuit

PIN = "a86753f5f94e1f70baaa2afe068caf99b27b517a7e230e3a30ea5f6d9eba78ef"


def actual(lab, events):
    active = None
    values, states = [], []
    for t, row in enumerate(lab.future):
        if t in events:
            active = lab.seed % 3 if active is None else None
        states.append("base" if active is None else f"off.{active}")
        values.append(float(lab.state((row,), off=active)[0] @ [1., -.8, 1.1]))
    return values, states


def assess(plan, events, truth, states):
    errors = np.asarray(plan["values"])-truth
    chosen = plan["states"]
    delays, missed = [], 0
    for start, end in zip(events, events[1:]+(len(chosen),)):
        first = next((t for t in range(start, end) if chosen[t] == states[t]), end)
        delays.append(first-start)
        missed += first == end
    last, false = "base", 0
    for t, mode in enumerate(chosen):
        if mode is not None:
            false += mode != last and mode != states[t]
            last = mode
    info = dict(errors=np.flatnonzero(abs(errors) > .03).tolist(), rms=rms(errors),
                cost=sum(len(c[2]) for c in plan["checks"]), delays=delays,
                undetected=missed, false=false, unresolved=chosen.count(None),
                wrong=sum(a != b for a, b in zip(chosen, states)))
    if plan["risk"]:
        p = np.array(plan["risk"])
        event = np.isin(np.arange(len(p)), events)
        info.update(brier=float(np.mean((p-event)**2)),
                    hits=int(np.sum((p >= .35) & event)), alarms=int(np.sum((p >= .35) & ~event)))
    return info


def summarize(rows, method):
    runs = [r["runs"][method] for r in rows]
    delays = sum((r["delays"] for r in runs), [])
    info = dict(steps=len(rows)*STEPS, misses=sum(len(r["errors"]) for r in runs),
                rms=rms([r["rms"] for r in runs]), events=len(delays),
                delay=float(np.mean(delays)) if delays else None,
                **{k: sum(r[k] for r in runs)
                   for k in ("cost", "undetected", "false", "unresolved", "wrong")})
    tested = [r for r in runs if "brier" in r]
    if tested:
        info.update(risk_steps=len(tested)*STEPS, brier=float(np.mean([r["brier"] for r in tested])),
                    hits=sum(r["hits"] for r in tested), alarms=sum(r["alarms"] for r in tested))
    return info


def evaluate(frozen, methods, scenarios, seeds, candidate):
    rows = []
    for block in frozen["paired"]:
        seed, case = block["seed"], block["case"]
        lab = Circuit(seed, "coupled", 2)
        _, changes = environment(seed, case)
        truth, states = actual(lab, changes)
        scores = {m: assess(block["runs"][m], changes, truth, states) for m in methods}
        rows.append(dict(seed=seed, case=case, observed=truth, modes=states,
                         changes=changes, runs=scores))
    summary = {k: {m: summarize([r for r in rows if k == "all" or r["case"] == k], m)
                   for m in methods} for k in (*scenarios, "all")}
    delta = {m: interval([np.mean([len(r["runs"][candidate]["errors"])-len(r["runs"][m]["errors"])
                         for r in rows if r["seed"] == seed]) for seed in seeds])
             for m in methods if m != candidate}
    setup = [log for s in frozen["setups"] for log in (*s["donors"], s["target"])]
    # One shared preparation per block, telemetry and labels charged even to ablations.
    ledger = dict(training=64*STEPS*5, preparation=len(seeds)*12*(2*(58+48)+58+18),
                  used_preparation=12*sum(58+log["questions"] for log in setup),
                  telemetry=len(rows)*STEPS*4, max_controls=len(rows)*12, goals=len(rows)*STEPS)
    return dict(paired=rows, summary=summary, delta=delta, ledger=ledger)


def replay(name, pin, generate):
    data = (ROOT/name).read_bytes()
    if sha256(data.replace(b"\r\n", b"\n")).hexdigest() != pin:
        raise ValueError("unexpected forecast file")
    frozen = json.loads(data)
    check(json.loads(json.dumps(generate(), allow_nan=False)), frozen, name)
    return frozen


def run():
    frozen = replay("forecasts.json", PIN, forecast)
    return dict(pin=PIN, **evaluate(frozen, METHODS, CASES, SEEDS, "learned"))


if __name__ == "__main__":
    save("scoring", run())
