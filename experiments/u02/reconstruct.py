"""Blind ranking of missing first steps. Outcomes are opened in evaluate only."""
from dataclasses import replace
from collections import Counter
import json
from pathlib import Path
import numpy as np
from hkb.semantic import SemanticModel, continue_path
from hkb.core import digest
from .worlds import synthetic, external

SEEDS = (2111,2137,2179)
SIZES = (1000,5000,10000)
TASKS = ("83A","85A","86A")


def predictions(w, seed):
    for i, group in enumerate(w.groups):
        if any(set(group) & set(other) for other in w.groups[i+1:]):
            raise ValueError("group leak")
    rng = np.random.default_rng(seed)
    train = w.view.extract(w.world,w.train,training=True)
    cal = w.view.extract(w.world,w.cal)
    test = w.view.extract(w.world,w.test)
    if w.view.outputs:
        profiles = [{x for row in panel.targets for x in row} for panel in (train,cal,test)]
        assert all(not (a & b) for i,a in enumerate(profiles) for b in profiles[i+1:])
    # Input intervention only. No recalibration on the degraded test subset.
    damaged = replace(test, records=tuple(tuple(None if rng.random()<.30 else x for x in row)
                                         for row in test.records))
    before = w.world.version
    scores, adaptive = {}, {}
    for method in ("prior","neighbors","linear","uniform","permuted","adaptive"):
        model = SemanticModel(train, "adaptive" if method=="permuted" else method,
                              permutation=rng.permutation(len(w.train)) if method=="permuted" else None)
        scores[method] = model.scores(test)
        scores[method+"_masked"] = model.scores(damaged)
        if method=="adaptive":
            calibrator = model.calibrate(cal,w.cal_labels)
            blocks = []
            for t,weight in zip(model.space.terms,model.space.weights):
                name = " × ".join("/".join(w.view.inputs[i]) for i in t)
                blocks.append([name,round(float(weight),6)])
            adaptive["weights"] = sorted(blocks,key=lambda t:-t[1])
            adaptive["calibration"] = [round(calibrator.threshold,9),calibrator.key]
            adaptive["clear"] = model.propose(test,calibrator)
            adaptive["masked"] = model.propose(damaged,calibrator)
            adaptive["width"] = model.x.shape[1]
    assert before == digest(w.world.dump())
    return scores, adaptive


def ranking(scores, labels):
    ordered = scores.max(axis=1,keepdims=True)
    tied = (ordered - scores < 1e-10).sum(1)>1
    best = scores.argmax(1)
    actual = scores[np.arange(len(labels)),labels][:,None]
    ranks = 1 + (scores > actual+1e-10).sum(1) + ((abs(scores-actual)<1e-10).sum(1)-1)/2
    return {"correct": int(((best==labels)&~tied).sum()), "ties":int(tied.sum()),
            "rr_sum":round(float((1/ranks).sum()),8)}


def evaluate(w, seed):
    scores, adaptive = predictions(w,seed)
    labels = np.asarray([q.candidates.index(v) for q,v in zip(w.test,w.test_labels)])
    metrics = {m:ranking(s,labels) for m,s in scores.items()}
    for k in ("clear","masked"):
        proposals = adaptive.pop(k)
        stats = Counter()
        for q,p,truth in zip(w.test,proposals,w.test_labels):
            stats[p.status]+=1
            stats["covered"]+=int(truth in p.choices)
            stats["count"]+=len(p.choices)
            if p.status=="hypothesis":
                stats["wrong_singleton"]+=int(p.choices[0]!=truth)
            if w.view.outputs:
                suffix = continue_path(w.world,p,("zone",))
                if len(suffix)==1:
                    stats["unique_zone"]+=1
                    stats["zone_correct"]+=int(suffix[0]==w.world.lookup(q.scope,truth,"zone")[0].obj)
        adaptive[k] = dict(stats)
        adaptive[k+"_digest"] = digest([(p.subject,p.choices,p.status) for p in proposals])
    graph = sum(bool(w.world.lookup(q.scope,q.subject,w.view.relation)) for q in w.test)
    assert graph == 0
    return {"n":len(labels),"fit":len(w.train),"cal":len(w.cal),"map":w.world.version,
            "graph_answered":graph, "metrics":metrics,"adaptive":adaptive,
            "test_groups":len(w.groups[-1]),"groups_digest":digest(w.groups),
            "visible":len(w.world.facts)}


def aggregate(rows):
    n = sum(r["n"] for r in rows)
    top = {k:sum(r["metrics"][k]["correct"] for r in rows) for k in rows[0]["metrics"]}
    panel = {}
    for k in ("clear","masked"):
        counts = sum((Counter(r["adaptive"][k]) for r in rows),Counter())
        panel[k] = dict(counts)
    return dict(n=n, correct=top,sets=panel)


def run():
    data = {}
    for size in SIZES:
        rows = [dict(seed=s,**evaluate(synthetic(size,s),s)) for s in SEEDS]
        data[str(size)] = {"total":aggregate(rows),"rows":rows}
        print(size, data[str(size)]["total"],flush=True)
    for t,target in enumerate(TASKS):
        rows = [dict(fold=i,**evaluate(external(target,i),2200+10*t+i)) for i in range(5)]
        data[target] = {"total":aggregate(rows),"rows":rows}
        print(target,data[target]["total"],flush=True)
    return data


def write(folder):
    folder.mkdir(exist_ok=True,parents=True)
    for task,block in run().items():
        (folder/f"{task}.json").write_text(json.dumps(block,ensure_ascii=False,indent=2)+"\n",
                                           encoding="utf-8")


if __name__=="__main__":
    write(Path("runs/u02"))
