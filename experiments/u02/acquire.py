"""Hide measurable fields and open one answer only after freezing a question."""
from dataclasses import replace
from collections import Counter
import json
from pathlib import Path
import numpy as np
from hkb.semantic import SemanticModel
from hkb.acquisition import recommend
from hkb.core import digest
from .worlds import external,synthetic
from .reconstruct import TASKS


def measure(split,seed):
    rng = np.random.default_rng(seed)
    view = split.view
    model=SemanticModel(view.extract(split.world,split.train,training=True))
    original=view.extract(split.world,split.test)
    holes=[]
    for row in original.records:
        known=[i for i,v in enumerate(row) if v is not None]
        holes.append(tuple(sorted(map(int,rng.choice(known,min(3,len(known)-2),replace=False)))))
    masked=view.extract(split.world,split.test,hide=holes)
    questions=recommend(model,masked,holes)
    importance = [sum(w*w for w,t in zip(model.space.weights,model.space.terms) if i in t)
                  for i in range(len(view.inputs))]
    fixed=[max(h,key=lambda j:importance[j]) for h in holes]
    picked=[view.inputs.index(q.path) if q.path else None for q in questions]
    # Open response values now. Score each action on exactly the same masks.
    truth=np.array([q.candidates.index(v) for q,v in zip(split.test,split.test_labels)])
    def correct(panel):
        scores=model.scores(panel)
        unique=(scores.max(axis=1,keepdims=True)-scores<1e-10).sum(1)==1
        return unique & (scores.argmax(axis=1)==truth)
    baseline=correct(masked)
    actual=[]
    for slot in range(max(map(len,holes))):
        values=[]
        for h,row,old in zip(holes,masked.records,original.records):
            j=h[slot] if slot<len(h) else None
            values.append(row if j is None else row[:j]+(old[j],)+row[j+1:])
        actual.append(correct(replace(masked,records=tuple(values))))
    def after(i,j):
        return bool(baseline[i]) if j is None else bool(actual[holes[i].index(j)][i])
    final=[after(i,j) for i,j in enumerate(picked)]
    rates=[np.mean([after(i,j) for j in h]) for i,h in enumerate(holes)]
    return dict(n=len(holes),before=int(baseline.sum()),active=sum(final),
                improved=int(np.sum(~baseline & final)),damaged=int(np.sum(baseline & ~np.array(final))),
                uniform_expected=round(float(sum(rates)),8),fixed=sum(after(i,j) for i,j in enumerate(fixed)),
                oracle=sum(any(after(i,j) for j in h) or bool(baseline[i]) for i,h in enumerate(holes)),
                requests=sum(j is not None for j in picked),fingerprint=digest([holes,picked,final]),
                selected=dict(Counter("/".join(q.path or ("none",)) for q in questions)))


def run():
    data={"synthetic":[dict(seed=s,**measure(synthetic(10000,s),s)) for s in (2401,2417,2437)]}
    for t,target in enumerate(TASKS):
        data[target]=[dict(fold=i,**measure(external(target,i),2510+t*10+i)) for i in range(5)]
    return data


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
