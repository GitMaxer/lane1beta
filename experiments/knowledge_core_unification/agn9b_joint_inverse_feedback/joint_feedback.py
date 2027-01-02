"""Strict FIT-only joint candidate admission, no CAL/HELD selection."""
from homeostatic_gate import arm_gate
def select(panel,candidates):
    decisions=[]
    for arm,(kind,scale,linear,sham) in candidates.items():
        g=arm_gate(panel,arm);l=arm_gate(panel,linear);s=arm_gate(panel,sham)
        ok=bool(g['calibrated'] and g['gain']>max(0.,l['gain'],s['gain'])+1e-12)
        decisions.append(dict(arm=arm,kind=kind,scale=scale,linear=linear,sham=sham,gate=g,linear_gate=l,sham_gate=s,eligible=ok))
    good=[x for x in decisions if x['eligible']]
    return (max(good,key=lambda x:(x['gate']['gain'],-x['scale'],x['arm'])) if good else None),decisions
