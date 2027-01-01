"""One complete disagreement, a vocabulary transfer and a blind prediction."""
import numpy as np
from hkb import TemporalMemory
from .lab import Lab
from .reform import DisagreementLab
from .innovations import Disturbance


def main():
    w = DisagreementLab(10300, "square")
    memory = TemporalMemory().learn(w.schedule, w.read, seed=w.seed)
    d = memory.resolve(w.rig)
    print("Initial mismatch", d.surprises)
    print("Rivals", [m.error for m in d.search.alternatives])
    print("Intervention", d.question, "errors", d.errors)
    print("New experiments", d.new_questions)
    print("New coordinate", d.accepted.concept)
    print("Coefficients", d.accepted.coefficients)
    print("Definitions", len(memory.definitions(w.rig)), "audits", d.audit_errors)

    a, b = Lab(10400, "multiscale"), Lab(10400, "multiscale", release=1)
    b.weight *= -1.14
    first = TemporalMemory().learn(a.schedule, a.read, seed=a.seed)
    second = first.learn(b.schedule, b.read, seed=b.seed, transfer=True)
    print("Search before and after transfer")
    for result in second.history:
        print(result.search.trials)
    held = second.without(a.rig.sources[0].name)
    print("After withdrawal", held.resolve(a.rig), held.resolve(b.rig))

    parent, hidden = Lab(10500, "delayed"), Disturbance(10500, "square")
    base = TemporalMemory().learn(parent.schedule, parent.read, seed=parent.seed)
    updated = base.monitor(parent.rig, hidden.schedule, hidden.read, seed=hidden.seed)
    item = updated.monitors[0]
    print("Unforced signal", item.status, item.candidate.lag, item.candidate.power)
    joint, x, y = hidden.blind()
    predicted = updated.predict_masked(parent.rig, joint, x)
    print("Blind MAE / nominal", np.mean(abs(y-predicted)/joint.target.base))


if __name__ == "__main__":
    main()
