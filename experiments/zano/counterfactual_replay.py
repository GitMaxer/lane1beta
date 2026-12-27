"""Evaluate candidate weights without mutating the live mesh."""
import copy
import math

def evaluate(mesh, candidates, drives, targets, penalty=.01):
    drives=tuple(tuple(x) for x in drives)
    targets=tuple(tuple(x) for x in targets)
    if not drives or len(drives)!=len(targets) or not math.isfinite(penalty) or penalty<0:
        raise ValueError("evaluation")
    if any(len(t)!=mesh.n or any(not math.isfinite(v) or not 0<=v<=1 for v in t) for t in targets):
        raise ValueError("targets")
    baseline=tuple(mesh.w)
    def score(weights):
        if len(weights)!=len(baseline) or any(not math.isfinite(v) or abs(v)>1 for v in weights):
            raise ValueError("weights")
        trial=copy.deepcopy(mesh)
        trial.w=list(weights)
        loss=0.
        for drive,target in zip(drives,targets):
            y=trial.tick(drive,da=0.)
            loss+=sum((a-b)**2 for a,b in zip(y,target))
        return loss/(len(drives)*mesh.n)+penalty*sum(abs(a-b) for a,b in zip(weights,baseline))
    best=baseline
    initial=score(best)
    value=initial
    for candidate in candidates:
        candidate=tuple(candidate)
        s=score(candidate)
        if s<value:
            best,value=candidate,s
    return best,initial,value
