"""Offline conditional chemistry envelope, no production owner or learning policy.

Real-analysis bounds for a fixed-phase, 1 ms ATP/ADO/pressure and raw
plasticity-gate submodel. Numeric guard is conservative for this fixture,
not formal directed-rounding interval arithmetic or a certificate for G3.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

BASE='4fb26f7c28603a8dcab3b4e4120e4d213ecb66be'
SOURCE_SHA='bd0f4e4e85d412e66c92b4913520d80d5725ac1eb8d93d7defcd7db432dbabb9'
SOURCE=Path(__file__).resolve().parents[2]/'docs/research/night-lab-20261227/round-13-chem-twin-evidence.json'
NAMES=('atp0','atp1','ado0','ado1','pressure','da','ne','ecb','cort')
INPUTS=('load0','load1','novelty_clipped','calcium_saturated','stress_clipped','intero_drive')
MAX_STATE=np.array([1.,1.,1.,1.,1.,2.,2.,1.2,2.])
# Loads <=1000 explicitly scoped as R13 admitted model domain, not native limit.
MAX_INPUT=np.array([1000.,1000.,1.,1.,1.,1.])
EPS=2e-12


def state(s):
    return np.array([*s['atp'],*s['ado'],*(s[k] for k in ('pressure','da','ne','ecb','cort'))],dtype=np.float64)


def sources(row,p):
    d=row['inputs']; ca=d['ca_mean']
    if any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in (*d['effective_load'],ca,d['novelty'],d['stress'],row['intero_drive'])) or not math.isfinite(ca+p['calcium_half_saturation']):
        raise ValueError('invalid physical source receipt')
    return np.array([*d['effective_load'],min(1.,d['novelty']),ca/(ca+p['calcium_half_saturation']),
                     min(1.,d['stress']),row['intero_drive']],dtype=np.float64)


def checked_box(lo,hi,maximum):
    lo,hi=np.asarray(lo,dtype=np.float64),np.asarray(hi,dtype=np.float64)
    if (lo.shape!=maximum.shape or hi.shape!=maximum.shape or not np.isfinite(lo).all() or not np.isfinite(hi).all()
            or (lo<0).any() or (hi>maximum).any() or (lo>hi).any()):
        raise ValueError('unsupported or malformed interval')
    return lo,hi


def covers(box,actual,tol=EPS):
    lo,hi=box; a=np.asarray(actual)
    return bool(np.all(a>=lo-tol) and np.all(a<=hi+tol))


def cfg_admitted(p,cfg,threshold,gain):
    # Pin the tested law's representable coefficient region. No generic
    # guarantee for arbitrary custom physiological parameters.
    positive_p=('atp_recovery_tau_ms','ado_clearance_tau_ms','process_s_tau_ms','process_s_sleep_tau_ms',
                'sleep_recovery_multiplier','sleep_ado_clearance_multiplier','nrem_min_ms','rem_duration_ms','integration_step_ms')
    positive_c=('da_tau_tonic','ne_tau','ecb_tau','cort_tau_nongenomic','theta_stress')
    nonnegative_p=('atp_burn_per_ms','ado_production_per_ms','da_tonic_target','ne_baseline','ne_novelty_gain','ecb_target_max','cort_baseline','cort_stress_gain')
    nonnegative_c=('alpha_da','beta_ne','kappa_ecb','theta_energy','sleep_threshold')
    for mapping,keys,lower in ((p,positive_p,1e-8),(cfg,positive_c,1e-8),(p,nonnegative_p,0.),(cfg,nonnegative_c,0.)):
        if any(not math.isfinite(mapping[k]) or not lower<=mapping[k]<=1e9 for k in keys):raise ValueError('unsupported model coefficients')
    if not (math.isfinite(threshold) and math.isfinite(gain) and 0<=threshold<=1 and 0<=gain<=1):raise ValueError('invalid actuator coefficients')
    if not (p['da_tonic_target']<=2 and p['ne_baseline']+p['ne_novelty_gain']<=2 and p['ecb_target_max']<=1.2 and p['cort_baseline']+p['cort_stress_gain']<=2 and cfg['theta_energy']<=1 and cfg['sleep_threshold']<=1):raise ValueError('invalid target range')


def phase_guard(hi,clock,p,cfg,dt):
    if dt!=1 or dt>p['integration_step_ms'] or type(clock['tick']) is not int or clock['tick']<0 or not math.isfinite(clock['time_ms']) or clock['time_ms']<0 or not math.isfinite(clock['phase_elapsed_ms']) or clock['phase_elapsed_ms']<0:
        return False
    phase=clock['phase']
    if phase=='awake':return hi[4]+dt/p['process_s_tau_ms']<cfg['sleep_threshold']
    if phase=='nrem':return clock['phase_elapsed_ms']+dt<p['nrem_min_ms']
    if phase=='rem':return clock['phase_elapsed_ms']+dt<p['rem_duration_ms']
    return False


def pool_pressure(x,loads,p,phase):
    """Independent fixed-phase held load ATP/ADO and convolution, dt=1."""
    sleeping=phase!='awake'
    rec=(p['sleep_recovery_multiplier'] if sleeping else 1.)/p['atp_recovery_tau_ms']
    k=rec+p['atp_burn_per_ms']*loads; e=np.exp(-k)
    atp=x[:2]*e+rec*(-np.expm1(-k))/k
    clear=(p['sleep_ado_clearance_multiplier'] if sleeping else 1.)/p['ado_clearance_tau_ms']
    prod=p['ado_production_per_ms']*loads; ka=prod+clear; eq=prod/ka; ea=np.exp(-ka)
    ado=x[2:4]*ea+eq*(-np.expm1(-ka))
    if sleeping:pressure=x[4]*math.exp(-1/p['process_s_sleep_tau_ms'])
    else:
        kp=1/p['process_s_tau_ms']; ep=math.exp(-kp); gap=kp-ka
        conv=np.array([kp*ep if g==0 else kp*max(float(dec),ep)*(-math.expm1(-abs(float(g))))/abs(float(g)) for dec,g in zip(ea,gap)])
        pressure=float(eq.mean()+(x[4]-eq.mean())*ep+((x[2:4]-eq)*conv).mean())
    return atp,ado,pressure


def mod_state(x,u,p,cfg):
    def relax(v,target,tau):return target+(v-target)*math.exp(-1/tau)
    return np.array([relax(x[5],p['da_tonic_target'],cfg['da_tau_tonic']),
        relax(x[6],p['ne_baseline']+p['ne_novelty_gain']*u[2],cfg['ne_tau']),
        relax(x[7],p['ecb_target_max']*u[3],cfg['ecb_tau']),
        relax(x[8],p['cort_baseline']+p['cort_stress_gain']*u[4],cfg['cort_tau_nongenomic'])])


def padded(lo,hi):
    return np.maximum(0.,lo-EPS),np.minimum(MAX_STATE,hi+EPS)


def gate_interval(box,phase,cfg):
    lo,hi=box; e0,e1=float(lo[:2].mean()),float(hi[:2].mean())
    def cort(v):return 1. if v<cfg['theta_stress'] else max(.1,cfg['theta_stress']/(v+1e-6))
    def chem(d,n,ecb,c):return max(0.,cfg['alpha_da']*d+cfg['beta_ne']*n)*max(0.,1-cfg['kappa_ecb']*ecb)*cort(c)
    always=phase=='awake' and e0>cfg['theta_energy'] and hi[4]<cfg['sleep_threshold']
    possible=phase=='awake' and e1>cfg['theta_energy'] and lo[4]<cfg['sleep_threshold']
    a=chem(lo[5],lo[6],hi[7],hi[8])*e0 if always else 0.
    b=chem(hi[5],hi[6],lo[7],lo[8])*e1 if possible else 0.
    # If Boolean admission is demonstrably closed, retain exact zero.
    result=(max(0.,a-EPS),b+EPS if possible and b>0 else 0.)
    return result,('OPEN' if result[0]>0 else 'CLOSED' if result[1]==0 else 'UNCERTAIN')


def allzone_energy_status(box,gate_status,cfg):
    """Strict ATP admission on every zone, separate from global mean.

    This is only an energy/dynamics prerequisite, not actual learning_enabled
    (which additionally depends on runtime training/configuration/route).
    """
    lo,hi=box; threshold=cfg['theta_energy']
    zones=['OPEN' if a>threshold else 'CLOSED' if b<=threshold else 'UNCERTAIN' for a,b in zip(lo[:2],hi[:2])]
    allzone='CLOSED' if gate_status=='CLOSED' or 'CLOSED' in zones else 'OPEN' if gate_status=='OPEN' and all(v=='OPEN' for v in zones) else 'UNCERTAIN'
    return zones,allzone


def envelope(initial,inputs,clock,p,cfg,threshold,gain,dt=1.):
    lo,hi=checked_box(*initial,MAX_STATE); u0,u1=checked_box(*inputs,MAX_INPUT)
    cfg_admitted(p,cfg,threshold,gain)
    if not phase_guard(hi,clock,p,cfg,dt):return None
    phase=clock['phase']
    a0=pool_pressure(lo,u1[:2],p,phase)[0]
    a1=pool_pressure(hi,u0[:2],p,phase)[0]
    _,d0,s0=pool_pressure(lo,u0[:2],p,phase)
    _,d1,s1=pool_pressure(hi,u1[:2],p,phase)
    raw=padded(np.r_[a0,d0,s0,mod_state(lo,u0,p,cfg)],np.r_[a1,d1,s1,mod_state(hi,u1,p,cfg)])
    # The downstream actuator is monotone nondecreasing but jumps at strict
    # drive > threshold. The raw physical phase of this tick stays unchanged.
    def extra(d):return gain*d if phase=='awake' and d>threshold else 0.
    full=(raw[0].copy(),raw[1].copy())
    full[0][4]=min(1.,max(0.,full[0][4]+extra(u0[5])-EPS))
    full[1][4]=min(1.,full[1][4]+extra(u1[5])+EPS)
    g,status=gate_interval(raw,phase,cfg); postg,poststatus=gate_interval(full,phase,cfg)
    zones,allzone=allzone_energy_status(raw,status,cfg)
    return dict(raw=raw,full=full,gate=g,gate_status=status,full_gate=postg,full_gate_status=poststatus,zone_energy_status=zones,allzone_energy_status=allzone,
                clock=dict(phase=phase,tick=clock['tick']+1,time_ms=clock['time_ms']+dt,phase_elapsed_ms=clock['phase_elapsed_ms']+dt))


def fit_radii(episodes):
    """Per-phase maximum consecutive source change, training episodes only."""
    acc={}
    for ep in episodes:
        if ep['split']!='train':continue
        rows=ep['records']
        for prev,row in zip(rows,rows[1:]):
            phase=row['pre']['phase']
            if prev['pre']['phase']!=phase or prev['raw_after']['phase']!=phase:continue
            v=np.abs(sources(row,ep['p'])-sources(prev,ep['p']))
            acc[phase]=np.maximum(acc.get(phase,np.zeros(len(INPUTS))),v)
    return acc


def load_source(path=SOURCE):
    b=Path(path).read_bytes()
    if hashlib.sha256(b).hexdigest()!=SOURCE_SHA:raise ValueError('R13 evidence digest mismatch')
    return json.loads(b)


def evaluate(data):
    episodes=data['episodes']; radii=fit_radii(episodes)
    results={}; counts={k:{'admitted':0,'abstained':0,'source_supported':0,'raw_covered':0,'full_covered':0,'gate_covered':0,'gate_status':{},'allzone_energy_status':{},'width_sum':np.zeros(len(NAMES)), 'raw_gate_width_sum':0.,'pressure_without_feedback_misses':0} for k in ('point_conditioned','previous_source','global_box_open_loop')}
    def add(key,pred,row,actual_input,input_box):
        d=counts[key]
        if pred is None:d['abstained']+=1;return
        d['admitted']+=1; supported=covers(input_box,actual_input)
        d['source_supported']+=int(supported)
        phase_match=pred['clock']['phase']==row['raw_after']['phase'] and all(pred['clock'][k]==row['raw_after'][k] for k in ('tick','time_ms','phase_elapsed_ms'))
        rcover=phase_match and covers(pred['raw'],state(row['raw_after'])); fcover=phase_match and covers(pred['full'],state(row['full_post']))
        gcover=bool(phase_match and pred['gate'][0]-EPS<=row['advance_raw_gate']<=pred['gate'][1]+EPS)
        d['raw_covered']+=int(rcover);d['full_covered']+=int(fcover);d['gate_covered']+=int(gcover)
        d['pressure_without_feedback_misses']+=int(not pred['raw'][0][4]-EPS<=row['full_post']['pressure']<=pred['raw'][1][4]+EPS)
        d['width_sum']+=pred['full'][1]-pred['full'][0]; d['raw_gate_width_sum']+=pred['gate'][1]-pred['gate'][0]
        label=pred['gate_status']; d['gate_status'][label]=d['gate_status'].get(label,0)+1
        zlabel=pred['allzone_energy_status'];d['allzone_energy_status'][zlabel]=d['allzone_energy_status'].get(zlabel,0)+1
        return dict(source_supported=supported,raw_covered=rcover,full_covered=fcover,gate_covered=gcover,gate_status=label,
                    gate=list(pred['gate']),zone_energy_status=pred['zone_energy_status'],allzone_energy_status=zlabel,full_gate_status=pred['full_gate_status'],full_pressure=[float(v[4]) for v in pred['full']])
    for ep in episodes:
        if ep['split']!='test':continue
        p,cfg=ep['p'],ep['cfg']; prev=None; open_state=None; open_clock=None; rows=[]
        for row in ep['records']:
            x=state(row['pre']); u=sources(row,p); clock=row['pre']; args=(p,cfg,row['intero_threshold'],row['intero_gain'],row['inputs']['dt_ms'])
            point=envelope((x,x),(u,u),clock,*args)
            metrics={'index':row['index'],'actual_raw_gate':row['advance_raw_gate'],'phase_before':clock['phase'],'phase_after':row['raw_after']['phase'],
                     'point_conditioned':add('point_conditioned',point,row,u,(u,u))}
            # This forecast uses only previous source measurements and training
            # radii, not current next-tick load or output; known current state.
            forecast=None; boxes=(np.zeros(len(INPUTS)),MAX_INPUT)
            if prev is not None and clock['phase'] in radii and prev['pre']['phase']==clock['phase'] and prev['raw_after']['phase']==clock['phase']:
                center=sources(prev,p); radius=radii[clock['phase']]
                boxes=(np.maximum(0.,center-radius-EPS),np.minimum(MAX_INPUT,center+radius+EPS))
                forecast=envelope((x,x),boxes,clock,*args)
            metrics['previous_source']=add('previous_source',forecast,row,u,boxes)
            # Full window only from its initial state, no future source or
            # measured feedback supplied. Once unsupported, stop this episode.
            if prev is None:open_state=(x,x);open_clock=clock
            globally=None
            if open_state is not None:
                globally=envelope(open_state,(np.zeros(len(INPUTS)),MAX_INPUT),open_clock,*args)
                if globally is not None:open_state=globally['full'];open_clock=globally['clock']
                else:open_state=None
            metrics['global_box_open_loop']=add('global_box_open_loop',globally,row,u,(np.zeros(len(INPUTS)),MAX_INPUT))
            rows.append(metrics);prev=row
        results[ep['name']]=rows
    for d in counts.values():
        d['mean_full_width']=dict(zip(NAMES,(d.pop('width_sum')/max(1,d['admitted'])).tolist()))
        d['mean_raw_gate_width']=d.pop('raw_gate_width_sum')/max(1,d['admitted'])
    return dict(baseline=BASE,source_sha256=SOURCE_SHA,source_inputs=INPUTS,train_radii={k:v.tolist() for k,v in radii.items()},heldout_rows=results,summary=counts,
                scope='conditional analytic submodel; no live policy/release or scientific acceptance')


def native_boundary():
    """Real near-boundary integrated tick; observe exactly and replay same owner."""
    from copy import deepcopy
    from dataclasses import asdict
    from unittest.mock import patch
    import torch
    from tools.probes.nightlab_round13_chem_twin import configure,state as native_state
    from ziwago.organism.trainer_handoff import data_sha256
    c=configure(313,'awake'); body=c.chemistry; body.process_s=.597
    anchor=c.life.export_tick_snapshot(c); before=native_state(body)
    p,cfg=asdict(body.physiology_cfg),asdict(body.cfg)
    raw=[]; method=type(body).advance
    def wrapped(self,*args,**kwargs):
        output=method(self,*args,**kwargs)
        raw.append((native_state(self),output['f_mod'],deepcopy(self.last_inputs)))
        return output
    cue=torch.ones(64)
    with patch.object(type(body),'advance',wrapped):out=c.life.tick(c,cue,route_lock_ids=[0,1])
    receipt,rawgate,d=raw[-1]; full=native_state(body); fullgate=body.f_mod()
    row={'inputs':d,'intero_drive':float(c.life._last_intero.allostatic_drive)}
    threshold,gain=c.life.cfg.intero_allostatic_threshold,c.life.cfg.intero_sleep_gain
    x=state(before); u=sources(row,p); low=u.copy(); high=u.copy(); low[5]=0.;high[5]=1.
    args=(p,cfg,threshold,gain,1.)
    point=envelope((x,x),(u,u),before,*args)
    unknown=envelope((x,x),(low,high),before,*args)
    assert point is not None and unknown is not None
    assert covers(point['raw'],state(receipt)) and covers(point['full'],state(full))
    assert point['gate_status']=='OPEN' and point['full_gate_status']=='CLOSED'
    assert unknown['gate_status']=='OPEN' and unknown['full_gate_status']=='UNCERTAIN'
    assert envelope(unknown['full'],(low,high),unknown['clock'],*args) is None
    digest=(data_sha256(c.life.export_tick_snapshot(c)),data_sha256(out.zone_event_frames[0].spikes_by_zone))
    c.life.restore_tick_snapshot(c,anchor)
    assert data_sha256(c.life.export_tick_snapshot(c))==data_sha256(anchor)
    out=c.life.tick(c,cue,route_lock_ids=[0,1])
    duplicate=(data_sha256(c.life.export_tick_snapshot(c)),data_sha256(out.zone_event_frames[0].spikes_by_zone))
    assert digest==duplicate
    return dict(pre_pressure=before['pressure'],raw_pressure=receipt['pressure'],full_pressure=full['pressure'],
                raw_gate=rawgate,full_gate=fullgate,phase_after=body.phase,drive=row['intero_drive'],threshold=threshold,gain=gain,
                point_raw_gate=list(point['gate']),point_full_gate=list(point['full_gate']),unknown_full_gate=list(unknown['full_gate']),
                unknown_full_pressure=[float(a[4]) for a in unknown['full']],unknown_status=unknown['full_gate_status'],
                next_tick_abstained=True,observer_plain_hashes_equal=True,hashes=list(digest))


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--native-boundary',action='store_true');args=cli.parse_args()
    result=evaluate(load_source())
    if args.native_boundary:result['native_boundary']=native_boundary()
    print(json.dumps(result,sort_keys=True,allow_nan=False))
