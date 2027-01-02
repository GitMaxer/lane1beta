"""Issue one-step decisions. Does not read the target meter on the forecast path."""
import json
import numpy as np
from hkb import Source, Sample, Foresight, HazardHistory, learn_hazard, setting
from hkb.experimental import locations
from .study import ROOT, research
from .transfer import donors
from .worlds import Circuit

CASES = ("stable", "warning", "silent", "decoy", "return", "late", "misleading")
METHODS = ("uniform", "paced", "learned", "delayed")
STEPS = 32
SEEDS = range(18400, 18416)


def environment(seed, case):
    """Simulated side channels with shared noise across matched scenarios."""
    rng = np.random.default_rng([seed, 81])
    noise = rng.normal(0., .33, (STEPS, 4))
    noise[:, 2:] += rng.normal(0., .6, (1, 2))
    t = int(rng.integers(10, 27))
    pair = (int(rng.integers(6, 13)), int(rng.integers(19, 29)))
    late, early = int(rng.integers(29, 32)), int(rng.integers(4, t-3))
    if case == "past":
        changes = rng.choice([0, 1, 2], p=[.1, .6, .3])
        events = ((), (int(rng.integers(5, 32)),), pair)[changes]
        pulses = tuple(i for i in events if rng.random() < .8)
        if rng.random() < .35:
            pulses += (int(rng.integers(4, 32)),)
    else:
        events, pulses = {
            "stable": ((), ()), "warning": ((t,), (t,)), "silent": ((t,), ()),
            "decoy": ((), (t,)), "return": (pair, pair), "late": ((late,), (late,)),
            "misleading": ((t,), (t, early))
        }[case]
    profile = np.array([[.3, .15, .1, 0.], [1., -.35, 0., .1], [1.65, -1.2, .2, 0.]])
    for step in pulses:
        noise[step-3:step] += rng.uniform(.8, 1.2)*profile
    return tuple(map(tuple, noise.tolist())), events


def training():
    for seed in range(18300, 18364):
        signals, changes = environment(seed, "past")
        yield HazardHistory(Source(f"past.{seed}"), signals,
                            tuple(t in changes for t in range(STEPS)))


def menus(lab):
    excluded = set(locations(lab.free+lab.forced+sum(lab.test, ()))) | {(64, 64)}
    available = [(x, y) for x in range(128) for y in range(128) if (x, y) not in excluded]
    rng = np.random.default_rng([lab.seed, 82])
    return tuple(tuple(available[i] for i in row)
                 for row in rng.choice(len(available), (STEPS, 48), replace=False))


def controller(lab, events):
    def observe(t, j, p):
        if p in locations(lab.future):
            raise ValueError("control on forecast path")
        off = lab.seed % 3 if sum(i <= t for i in events) % 2 else None
        value = float(lab.state((setting(*p),), off=off)[0] @ [1., -.8, 1.1])
        return Sample.read(Source(f"check.{t}.{j}"), [p], [value], mode=lab.setup.mode)
    return observe


def issue(book, version, path, model, method, signals, choices, observe):
    if version is None:
        return dict(values=[0.]*STEPS, risk=[], states=[None]*STEPS, checks=[])
    method, _, suffix = method.partition("_")
    monitor = Foresight(book, version.key, path, Source("telemetry"), policy=method,
                        targeted=suffix == "targeted",
                        model=model if method in ("learned", "delayed") else None)
    values, risks, states, checks = [], [], [], []
    for t in range(STEPS):
        appointment = monitor.plan()
        d = monitor.act(appointment, choices[t], observe)
        if appointment.probability is not None:
            risks.append(round(appointment.probability, 9))
        if appointment.inspect:
            checks.append([t, appointment.reason, [[*p, round(y, 9)]
                           for p, y in zip(d.controls, d.readings)]])
        states.append(d.selected)
        values.append(round(d.prediction[0], 9))
        monitor.ingest(t, signals[t])
    return dict(values=values, risk=risks, states=states, checks=checks)


def run(seeds=SEEDS, methods=METHODS):
    model = learn_hazard(training())
    rows, setups = [], []
    for seed in seeds:
        book, keys, logs = donors(seed)
        lab = Circuit(seed, "coupled", 2)
        log, version = research(lab, book=book, parents=keys, policy="modules", budget=18)
        setups.append(dict(seed=seed, donors=logs, target=log))
        choices = menus(lab)
        for case in CASES:
            signals, changes = environment(seed, case)
            observe = controller(lab, changes)
            runs = {m: issue(book, version, locations(lab.future), model, m, signals,
                             choices, observe) for m in methods}
            rows.append(dict(seed=seed, case=case, runs=runs))
    return dict(setups=setups, paired=rows)


if __name__ == "__main__":
    data = run()
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":"))
    with (ROOT/"forecasts.json").open("x", encoding="utf-8", newline="\n") as f:
        f.write(encoded+"\n")
    print(len(data["paired"]), "prospective runs sealed", len(encoded), "bytes")
