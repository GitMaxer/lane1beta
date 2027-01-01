"""Conservative native local one-step viability. No global/phase prediction or authority."""
import math
from experiments.knowledge_core_unification.yellow.y584.resources import verify_state
from experiments.knowledge_core_unification.yellow.y558.run import safety
EPS=1e-12

def applied_load(pre):
    verify_state(pre);ca=pre['previous_ca_by_zone'][:]
    if not any(ca) and pre['previous_ca']>0:ca=[pre['previous_ca']]*4
    h=pre['calcium_half'];g=pre['calcium_gain'];return [v+g*x/(x+h) for v,x in zip(pre['previous_load'],ca,strict=True)]

def next_pool(e,a,L,cfg):
    r=1/cfg['atp_recovery_tau_ms'];c=1/cfg['ado_clearance_tau_ms'];u=r+cfg['atp_burn_per_ms']*L;t=r/u;p=cfg['ado_production_per_ms']*L;v=p+c;b=p/v
    return t+(e-t)*math.exp(-u),b+(a-b)*math.exp(-v)

def predict(pre,cfg):
    if pre['phase']!='awake' or cfg['integration_step_ms']<1 or 1/cfg['atp_recovery_tau_ms']<1e-8 or 1/cfg['ado_clearance_tau_ms']<1e-8:raise ValueError('ordinary one-ms awake native pool integrator only')
    L=applied_load(pre);x=[next_pool(e,a,z,cfg) for e,a,z in zip(pre['atp'],pre['ado'],L,strict=True)];blocked=[e<.25-EPS or a>.75+EPS for e,a in x]
    ch=dict(tick=pre['tick'],phase=pre['phase'],atp=pre['atp'],ado=pre['ado'],global_ado=pre['global_ado']);safe=safety(ch)
    return dict(pre_safe=safe,predicted_local_atp=[v[0] for v in x],predicted_local_ado=[v[1] for v in x],previous_applied_load=L,definitely_local_blocked=blocked,conservative_safe=tuple(s and not b for s,b in zip(safe,blocked,strict=True)),physical_authority=False,global_phase_predicted=False,tolerance=EPS)

def choose_challenge(pre,cfg,demand):
    before=predict(pre,cfg);assert all(before['pre_safe']);L=before['previous_applied_load']
    for z in range(4):
        if demand[z]<=0:continue
        delta=next_pool(pre['atp'][z],.75,L[z],cfg)[1]-.75
        if delta>4*EPS:
            a=.75-delta/2
            if 0<a<.75 and next_pool(pre['atp'][z],a,L[z],cfg)[1]>.75+EPS:return dict(zone=z,imposed_ado=a,boundary_delta=delta,actual_previous_load=L[z])
    return None
