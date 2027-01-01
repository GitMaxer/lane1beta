"""Exploratory follow-up, after detecting the minority errors of 83A–86A."""
from collections import Counter, defaultdict
import json
from hkb import SemanticModel
from .worlds import external
from .reconstruct import TASKS


def measure(role):
    values = defaultdict(Counter)
    for i in range(5):
        d = external(role, i)
        train = d.view.extract(d.world, d.train, training=True)
        cal = d.view.extract(d.world, d.cal)
        test = d.view.extract(d.world, d.test)
        for method in ("adaptive","balanced"):
            model = SemanticModel(train,method)
            scores = model.scores(test)
            normal = model.calibrate(cal, d.cal_labels)
            protected = model.calibrate(cal, d.cal_labels, protect_classes=True)
            plain = model.propose(test,normal)
            wider = model.propose(test,protected)
            for q,row,y,p,w in zip(d.test,scores,d.test_labels,plain,wider):
                assert set(p.choices)<=set(w.choices)
                c = values[y]
                if method=="adaptive":
                    c["n"]+=1
                c[method] += int(q.candidates[row.argmax()]==y and sum(row.max()-row<1e-10)==1)
                for label,result in (("normal",p),("protected",w)):
                    tag = method+"_"+label
                    c[tag+"_covered"] += int(y in result.choices)
                    c[tag+"_one"] += int(len(result.choices)==1)
                    c[tag+"_wrong_one"] += int(len(result.choices)==1 and y not in result.choices)
                    c[tag+"_size"] += len(result.choices)
    counts = Counter()
    for c in values.values():
        counts.update(c)
    recall = {m:round(sum(c[m]/c["n"] for c in values.values())/len(values),6)
              for m in ("adaptive","balanced")}
    return dict(total=dict(counts),macro_recall=recall,by_value=dict(sorted(values.items())))


def run():
    return {r:measure(r) for r in TASKS+("88A","89A","90A")}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
