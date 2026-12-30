"""Detached restrictive group-preservation reference for HMCE evolution.
No model/source/runtime changes. Applies only to externally verified aligned
selection rows generated from the same observations. It never grants a
candidate refused by the original audit, and does not guarantee held retention.
"""
from collections import defaultdict
from dataclasses import replace
import math
from experiments.knowledge_core_unification.hmce.evolution import _audit as original_audit

def group_preserving_audit(edit,before,after,compact):
    if type(compact)is not bool or not before or len(before)!=len(after):
        raise ValueError("aligned nonempty selection rows")
    groups=defaultdict(list)
    for a,b in zip(before,after,strict=True):
        if len(a)!=3 or len(b)!=3 or type(a[0])is not str or a[0]!=b[0] or not a[0]:
            raise ValueError("same ordered source group")
        for r in (a,b):
            if type(r[1])not in (float,int) or not math.isfinite(r[1])or r[1]<0 or type(r[2])is not bool:
                raise ValueError("finite nonnegative error, literal availability")
        groups[a[0]].append((a[1],b[1],a[2],b[2]))
    trial=original_audit(edit,before,after,compact)
    if trial.status!="eligible":return trial
    # Inherit the exact old aggregate retention factor/absolute allowance,
    # applying to each externally independent source group separately.
    for values in groups.values():
        old=[r for r in values if r[2]]
        if not old:continue
        x=math.fsum(r[0]for r in old);y=math.fsum(r[1]for r in old)
        if any(not r[3]for r in old)or y>1.05*x+(1e-5*len(old)if compact else 0.)+1e-8:
            return replace(trial,status="source_group_retention")
    # Same 1% required gain under equal source-group rather than equal row mass.
    a=math.fsum(math.fsum(r[0]for r in v)/len(v)for v in groups.values())/len(groups)
    b=math.fsum(math.fsum(r[1]for r in v)/len(v)for v in groups.values())/len(groups)
    if b+1e-8>.99*a:return replace(trial,status="source_group_balance")
    return trial
