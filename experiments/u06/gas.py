"""Model experiments, not calibration data. CODATA R in J/(mol K)."""
from dataclasses import replace
import json
import numpy as np
from hkb.core import Fact, Role, Map
from hkb.investigation import Probe, Evidence, Investigation
from hkb.measurement import Measurement, NumericalLaw, Product, MeasurementMap, Correlations

R = 8.31446261815324
V = .024
LAW = NumericalLaw("ideal pressure", (("phase", "gas"),),
                   Product(R, "J/(mol K)", (("n", "mol", 1), ("T", "K", 1), ("V", "m3", -1))),
                   "P", "Pa", 0., 2., (("T", 150., 600.),), ("model", "CODATA-2022"), "1")
ROLES = ("n", "T", "V", "P", "Z")
UNITS = ("mol", "K", "m3", "Pa", "1")

# Illustrative conditional probabilities fixed for both the simulator and reader.
# Columns: instrument/units, missing input, outside scope, missing variable, law.
PROBES = (
    Probe("meter", "Does a reference calibration reveal a mismatch?", (.97,.02,.02,.04,.02)),
    Probe("record", "Does the raw record reveal a missing input?", (.04,.96,.04,.06,.02)),
    Probe("repeat", "Does an independent complete repeat reproduce it?", (.04,.12,.96,.96,.96)),
    Probe("range", "Does the effect disappear inside the proposed range?", (.12,.07,.95,.18,.10)),
    Probe("factor", "Does a separately measured factor predict the residual?", (.06,.07,.15,.97,.12)),
    Probe("general", "Does it persist across all controlled settings?", (.05,.04,.05,.06,.95)),
    Probe("state", "Does it vary with a controlled change of state?", (.10,.10,.95,.93,.10)),
    Probe("rebuild", "Does rebuilding the measurement chain remove it?", (.85,.90,.09,.04,.08)),
)


def example(name="start", *, temperature=300., factor=1.04, source=None, extra=True):
    """The extra factor is available as a separate observation, not an input of LAW."""
    source = name if source is None else source
    roles = tuple(Role(k, "sample", k) for k in (*ROLES, "phase"))
    facts = tuple(Fact(name+"."+k, "gas_lab", name, k, name+"."+k, source) for k in ROLES)
    facts += (Fact(name+".phase", "gas_lab", name, "phase", "gas", source),)
    world = Map({name: "sample", **{f.obj: f.role for f in facts}}, roles, facts)
    values = (1., temperature, V, R*temperature/V*factor, factor)
    uncertainties = (0., .3, 0., R*.3/V, .0001)
    readings = tuple(Measurement(f.key, float(x), unit, u, "1")
                     for f, x, unit, u in zip(facts[:5], values, UNITS, uncertainties))
    if not extra:
        readings = readings[:-1]
    layer = MeasurementMap(world, readings, (LAW,))
    corr = Correlations.independent(tuple(m.fact for m in readings))
    return layer, "gas_lab", name, corr


def assess(case):
    layer, scope, subject, corr = case
    return layer.evaluate(LAW, scope, subject, corr)


def propagation():
    rng = np.random.default_rng(6201)
    layer, scope, subject, diag = example(extra=False)
    initial = tuple(layer.readings.values())
    result = {}
    for rho in (-.95, 0., .95):
        matrix = np.eye(4)
        matrix[1, 3] = matrix[3, 1] = rho
        corr = Correlations(diag.facts, tuple(map(tuple, matrix.tolist())))
        pairs = rng.multivariate_normal((0., 0.), [[1., rho], [rho, 1.]], size=2000)
        counts = {}
        for shift in (0, 3):
            signals = [0, 0]
            for a, b in pairs:
                data = list(initial)
                data[1] = replace(data[1], value=float(300.+.3*a))
                data[3] = replace(data[3], value=float(R*300./V+data[3].u*(b+shift)))
                current = MeasurementMap(layer.world, data, (LAW,))
                for j, matrix in enumerate((diag, corr)):
                    check = current.evaluate(LAW, scope, subject, matrix)
                    assert check.status in ("collision", "compatible")
                    signals[j] += int(check.status == "collision")
            counts[str(shift)] = signals
        result[str(rho)] = counts
    return result


def diagnosis():
    rng = np.random.default_rng(6202)
    collision = assess(example())
    counts = {p: {str(k): [0, 0, 0] for k in (3, 5)}
              for p in ("random", "fixed", "information")}
    for cause, name in enumerate(collision.hypotheses):
        for _ in range(500):
            answers = {p.name: bool(rng.random() < p.yes[cause]) for p in PROBES}
            order = rng.permutation(len(PROBES))
            for policy in counts:
                process = Investigation(collision, PROBES)
                for j in range(5):
                    p = (process.choose() if policy == "information" else
                         PROBES[order[j] if policy == "random" else j])
                    process.observe(Evidence(process.key, p.name, answers[p.name], (p.name,), "1"))
                    if j+1 in (3, 5):
                        guess = process.hypothesis
                        counts[policy][str(j+1)][2 if guess is None else int(guess != name)] += 1
    return counts


def demonstrate():
    case = example()
    collision = assess(case)
    process = Investigation(collision, PROBES)
    for _ in range(5):
        p = process.choose()
        # Deterministic fixture for an independently measured multiplicative factor.
        process.observe(Evidence(process.key, p.name, p.yes[3] > .5, (p.name,), "1"))
    result = process.validate(case, (example("a", factor=1.06), example("b", factor=.95)), factor="Z")
    return dict(observed=collision.observed, predicted=collision.expected,
                residual=collision.residual, uncertainty=collision.uncertainty,
                limit=collision.threshold, status=collision.status,
                probes=[e.probe for e, state in process.history], hypothesis=process.hypothesis,
                posterior=process.posterior, state=result.state, audit=result.audit,
                parent=result.revision.parent, revision=result.revision.key)


def run():
    return dict(demo=demonstrate(), propagation=propagation(), diagnosis=diagnosis())


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
