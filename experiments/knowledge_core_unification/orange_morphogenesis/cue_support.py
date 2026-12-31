"""M27 empirical positive support floor for numeric cue read.
Same candidate-only 64D route and trusted M generation. Not a conformal or
OOD guarantee: four source-disjoint CAL points cannot certify arbitrary inputs.
"""
from dataclasses import replace
import numpy as np
from .cue_intervention import fit,_cue,_issue


def fit_support(owner,fr,cr,*,expected_owner,slack=.02):
    if type(slack) not in (int,float) or not np.isfinite(slack) or not 0<=slack<=.1:raise ValueError('bounded empirical slack')
    fr,cr=tuple(fr),tuple(cr);model=fit(owner,fr,cr,expected_owner=expected_owner)
    return _tighten(model,cr,slack=slack)

def _tighten(model,cr,*,slack=.02):
    gates=dict(model.gates);anchors=dict(model.anchors);positive={k:[] for k in gates}
    for r in cr:
        if r.key in gates and model.route(r.cue)==r.key:positive[r.key].append(float(np.asarray(anchors[r.key])@_cue(r.cue)))
    revised=[]
    for key,old in gates.items():
        scores=positive[key]
        if len(scores)>=2:
            # Nearest/negative-cal gate may be too permissive even when all
            # positive observations cluster far away. Preserve calibrated
            # coverage and tighten using the observed minimum minus fixed slack.
            new=max(old,min(scores)-slack)
            if sum(s>=new for s in scores)>=2:revised.append((key,float(new)))
    return _issue(replace(model,gates=tuple(revised)))
