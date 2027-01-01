"""Independent awake native chemistry pool replay and first legal local crossing.
No physical actuation, no extrapolated sample as evidence.
"""
import math
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y584.resources import verify_state


def pools(pre,post,dt,cfg):
    verify_state(pre);verify_state(post)
    if post['tick']!=pre['tick']+1 or pre['phase']!='awake' or dt!=1. or cfg['integration_step_ms']<dt:raise ValueError('single actual awake integration step')
    r=1/cfg['atp_recovery_tau_ms'];c=1/cfg['ado_clearance_tau_ms'];atp=[];ado=[]
    for e,a,L in zip(pre['atp'],pre['ado'],post['effective_load'],strict=True):
        u=r+cfg['atp_burn_per_ms']*L;t=r/u;atp.append(t+(e-t)*math.exp(-u*dt))
        p=cfg['ado_production_per_ms']*L;v=p+c;b=p/v;ado.append(b+(a-b)*math.exp(-v*dt))
    err=max(max(abs(x-y) for x,y in zip(atp,post['atp'])),max(abs(x-y) for x,y in zip(ado,post['ado'])))
    if err>4e-15:raise ValueError('actual native chemistry one-step pool inverse mismatch')
    return err


def classify(ch,demand):
    safe=safety(ch)
    if ch['phase']!='awake':return 'natural_sleep_boundary'
    if ch['global_ado']>.75 or not any(safe):return 'natural_global_refusal'
    if any(demand[z]>0 and not safe[z] for z in range(4)):return 'natural_needed_zone_block'
    return 'continue'


def thresholds(cfg):
    r=1/cfg['atp_recovery_tau_ms'];c=1/cfg['ado_clearance_tau_ms'];return dict(atp_constant_load_threshold=3*r/cfg['atp_burn_per_ms'],ado_constant_load_threshold=3*c/cfg['ado_production_per_ms'])


def observed_envelope(initial,max_load,n,cfg):
    """Retrospective constant worst measured-load comparison for awake prefix.
    Monotone scalar ODE, same initial pools; no future-load guarantee.
    """
    if type(n) is not int or n<1 or initial['phase']!='awake' or len(max_load)!=4 or any(not math.isfinite(L) or L<0 for L in max_load):raise ValueError('finite observed awake prefix only')
    r=1/cfg['atp_recovery_tau_ms'];c=1/cfg['ado_clearance_tau_ms'];lo=[];hi=[]
    for e,a,L in zip(initial['atp'],initial['ado'],max_load,strict=True):
        u=r+cfg['atp_burn_per_ms']*L;t=r/u
        p=cfg['ado_production_per_ms']*L;v=p+c;b=p/v
        lo.append(min(e,t+(e-t)*math.exp(-u*n)));hi.append(max(a,b+(a-b)*math.exp(-v*n)))
    return dict(atp_lower=lo,ado_upper=hi,retrospective_only=True)
