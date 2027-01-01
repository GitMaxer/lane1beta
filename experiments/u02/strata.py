"""Exploratory paired WALS error analysis. No refitting or selection on test errors."""
from collections import Counter, defaultdict
import csv
import json
from .worlds import external
from .prepare import DATA
from .reconstruct import TASKS
from hkb import SemanticModel


def analyze(role):
    with DATA.open(encoding="utf-8", newline="") as stream:
        family = {row["language"]: row["family"] for row in csv.DictReader(stream)}
    by_family, by_value = defaultdict(Counter), defaultdict(Counter)
    paired = Counter()
    seen = set()
    for fold in range(5):
        d = external(role, fold)
        fit = d.view.extract(d.world, d.train, training=True)
        test = d.view.extract(d.world, d.test)
        cal = d.view.extract(d.world, d.cal)
        model = SemanticModel(fit)
        answers = model.propose(test,model.calibrate(cal,d.cal_labels))
        scores = model.scores(test), SemanticModel(fit, "linear").scores(test)
        for i, (q,label,p) in enumerate(zip(d.test,d.test_labels,answers)):
            assert q.subject not in seen
            seen.add(q.subject)
            def right(matrix):
                z = matrix[i]
                return bool(sum(z.max()-z<1e-10)==1 and q.candidates[z.argmax()]==label)
            a,b = map(right,scores)
            paired["both" if a and b else "adaptive" if a else "linear" if b else "neither"]+=1
            for c in (by_value[label],by_family[family[q.subject]]):
                c.update(n=1,adaptive=int(a),linear=int(b),covered=int(label in p.choices),
                         singleton=int(len(p.choices)==1),
                         correct_singleton=int(p.choices==(label,)))

    def macro(groups):
        return {k:round(sum(c[k]/c["n"] for c in groups.values())/len(groups),7)
                for k in ("adaptive","linear","covered")}
    return dict(n=len(seen),paired=dict(paired),by_value=dict(sorted(by_value.items())),
                families=len(by_family),mean_family=macro(by_family),mean_value=macro(by_value))


def run():
    return {role:analyze(role) for role in TASKS}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
