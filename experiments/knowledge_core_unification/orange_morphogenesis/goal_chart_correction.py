"""M98 atomic source-qualified replacement of one observed transition.

Same independently witnessed participant, split, directed endpoints; new
record identity and measured raw frames. Rebuild only admissible when
all other charts and global gates remain bit-for-bit unchanged. Old
source retired; old receipts invalid under new generation. Caller must
authenticate the source archive externally, as in M81.
"""
from dataclasses import dataclass,replace,astuple
from .goal_context_owner import Evidence,Owner,Registry,build,issue_registry,verify,seal,fit_chart
from .intervention_geometry import _pin

@dataclass(frozen=True)
class Correction:
    old_owner:str
    old_registry:str
    new_owner:str
    new_registry:str
    old_group:str
    new_group:str
    old_source:str
    new_source:str
    state:str
    goal:str
    def digest(self):return _pin(('goal-chart-correction.v1',astuple(self)))

def correct(owner,registry,rows,old_group,replacement,*,expected_owner,expected_registry,expected_old_source,local_only=False):
    verify(owner,registry,expected_owner,expected_registry)
    rows=tuple(rows);inventory=dict(registry.rows)
    if len(rows)!=len(inventory) or any(type(r)is not Evidence for r in rows) or {r.group:r.digest() for r in rows}!=inventory:
        raise ValueError('complete current source inventory required')
    old=next((r for r in rows if r.group==old_group),None)
    if old is None or old.digest()!=expected_old_source or old.group in owner.retired or old.role not in ('transition_fit','transition_cal') or type(replacement)is not Evidence:
        raise ValueError('current transition source only')
    if replacement.group in inventory or replacement.group in owner.retired or (old.participant,old.role,old.state,old.goal)!=(replacement.participant,replacement.role,replacement.state,replacement.goal):
        raise ValueError('distinct replacement with unchanged witnessed scope')
    if (old.before,old.after)==(replacement.before,replacement.after):
        raise ValueError('new measured evidence required')
    nxt_rows=tuple(replacement if r.group==old_group else r for r in rows)
    nxt_reg=issue_registry(registry.source_pin,nxt_rows);rp=nxt_reg.digest()
    key=(old.state,old.goal)
    if local_only:
        # Same immutable current owner and source inventory, same participant
        # and calibration split. Only this chart's normal equations change.
        old_f=[x for x in rows if (x.state,x.goal)==key and x.role=="transition_fit"]
        old_c=[x for x in rows if (x.state,x.goal)==key and x.role=="transition_cal"]
        old_chart=next((x for x in owner.charts if (x.state,x.goal)==key),None)
        if fit_chart(*key,old_f,old_c,owner.width)!=old_chart:raise ValueError("affected original chart reconstruction mismatch")
        f=[x for x in nxt_rows if (x.state,x.goal)==key and x.role=="transition_fit"]
        c=[x for x in nxt_rows if (x.state,x.goal)==key and x.role=="transition_cal"]
        changed=fit_chart(*key,f,c,owner.width)
        fresh=replace(owner,registry_pin=rp,charts=tuple(changed if (x.state,x.goal)==key else x for x in owner.charts),retired=())
    else:fresh=build(nxt_reg,nxt_rows,owner.width,expected_registry=rp)
    if replace(owner,registry_pin=rp,charts=(),retired=())!=replace(fresh,charts=(),retired=()):
        raise ValueError('global gates changed')
    prev={(c.state,c.goal):c for c in owner.charts};new={(c.state,c.goal):c for c in fresh.charts}
    if set(prev)!=set(new) or key not in prev or old_group not in prev[key].groups or replacement.group not in new[key].groups or any(prev[k]!=new[k] for k in prev if k!=key):
        raise ValueError('correction escaped local chart')
    nxt=seal(replace(fresh,retired=tuple(sorted(owner.retired+(old_group,)))))
    op=nxt.digest();verify(nxt,nxt_reg,op,rp)
    receipt=Correction(expected_owner,expected_registry,op,rp,old_group,replacement.group,old.digest(),replacement.digest(),old.state,old.goal)
    return nxt,nxt_reg,nxt_rows,receipt
