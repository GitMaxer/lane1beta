"""Physical FIT-only block arbitration. Nothing in CAL/HELD is consumed.
Each perturbation uses the same native angle/dose; only orientation changes.
The selected components are subsequently tested jointly, not presumed additive.
"""
from homeostatic_gate import arm_gate

def select_blocks(panel, candidates, zones):
    # candidates maps names to (zone, operator, scale); only local arms.
    decisions=[]
    for arm,(z,op,scale) in candidates.items():
        if z not in range(zones) or scale<=0:raise ValueError('candidate ABI')
        decisions.append(dict(arm=arm,zone=z,operator=op,scale=scale,**arm_gate(panel,arm)))
    winners=[]
    for z in range(zones):
        eligible=[x for x in decisions if x['zone']==z and x['calibrated']]
        if eligible:winners.append(max(eligible,key=lambda x:(x['gain'],-x['scale'],x['arm'])))
    return winners,decisions
