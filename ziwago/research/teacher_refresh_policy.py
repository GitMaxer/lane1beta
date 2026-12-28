"""Research-only source observation drift, no holdout or target routing.

A fresh observation is independently acquired before comparison. This can
select which versions of retained teacher rows to keep, not save the acquisition
cost or delete native hippocampal history.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .native_continual import TrainingCapture

@dataclass(frozen=True)
class TeacherRefreshPolicy:
    relative_cutoff:float=.25
    def __post_init__(self):
        if not math.isfinite(self.relative_cutoff) or self.relative_cutoff<0:raise ValueError("invalid drift cutoff")
    def assess(self,old,new,*,expected_targets=None):
        if (type(old) is not TrainingCapture or type(new) is not TrainingCapture or old.case_id==new.case_id
            or old.family_id!=new.family_id or old.vocabulary!=new.vocabulary or old.coordinates_sha256!=new.coordinates_sha256
            or old.features.shape[1]!=new.features.shape[1]):
            raise ValueError("independent same-coordinate observed source required")
        if expected_targets is not None:
            if type(expected_targets) is not tuple or not expected_targets or any(type(t) is not int or t not in old.vocabulary for t in expected_targets):
                raise ValueError("invalid retained source label contract")
            def contained(targets):
                pos=0
                for t in targets.tolist():
                    while pos<len(expected_targets) and expected_targets[pos]!=t:pos+=1
                    if pos==len(expected_targets):return False
                    pos+=1
                return True
            if not contained(old.targets) or not contained(new.targets):raise ValueError("retained source label contract changed")
        if old.features.shape!=new.features.shape or not torch.equal(old.targets,new.targets) or old.eventless_positions!=new.eventless_positions:
            if expected_targets is None:raise ValueError("changed observed inventory requires retained source label contract")
            return dict(refresh=True,reason="observed_position_or_label_inventory_changed",relative=None,minimum_cosine=None,execution_permitted=False)
        if not len(new.features):return dict(refresh=False,reason="no_observed_rows",relative=None,minimum_cosine=None,execution_permitted=False)
        a=old.features.double();b=new.features.double()
        relative=float(((a-b).norm(dim=1)/a.norm(dim=1).clamp(min=1e-12)).max())
        cosine=float(torch.nn.functional.cosine_similarity(a,b,dim=1).min())
        return dict(refresh=relative>=self.relative_cutoff,reason="feature_drift" if relative>=self.relative_cutoff else "within_fixed_cutoff",relative=relative,minimum_cosine=cosine,execution_permitted=False)

def select_budget(assessments,maximum):
    """Choose highest observed source drift, fixed budget, stable source key tie."""
    if type(maximum) is not int or maximum<0 or type(assessments) is not dict or any(type(k) is not str for k in assessments):
        raise ValueError("invalid observed refresh budget")
    candidates=[]
    for k,r in assessments.items():
        if type(r.get("refresh")) is not bool:raise ValueError("invalid refresh receipt")
        if not r["refresh"]:continue
        score=r.get("relative")
        if score is not None and (not math.isfinite(score) or score<0):raise ValueError("invalid observed drift")
        candidates.append((-(score if score is not None else math.inf),k))
    return tuple(k for _,k in sorted(candidates)[:maximum])
