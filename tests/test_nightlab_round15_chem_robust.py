"""Offline conditional interval bounds plus real integrated feedback boundary."""
from copy import deepcopy
import numpy as np
import pytest
from tools.probes.nightlab_round15_chem_robust import (
    load_source,state,sources,envelope,MAX_INPUT,MAX_STATE,covers,fit_radii,evaluate,native_boundary,EPS,
)
from tools.probes.nightlab_round13_chem_twin import flow,downstream,gate


def test_heldout_calibration_separate_and_conditional_coverage():
    data=load_source(); r=evaluate(data); s=r['summary']
    assert (s['point_conditioned']['admitted'],s['point_conditioned']['full_covered'])==(35,35)
    assert s['point_conditioned']['pressure_without_feedback_misses']==13
    assert (s['previous_source']['admitted'],s['previous_source']['source_supported'],s['previous_source']['full_covered'])==(20,18,18)
    assert s['global_box_open_loop']['admitted']==s['global_box_open_loop']['full_covered']==30
    assert s['global_box_open_loop']['gate_status']=={'OPEN':18,'CLOSED':12}
    assert r['heldout_rows']['test-switch'][0]['point_conditioned'] is None
    assert all(v['global_box_open_loop'] is None for v in r['heldout_rows']['test-switch'])
    train_before=fit_radii(data['episodes'])
    for ep in data['episodes']:
        if ep['split']=='test':
            for row in ep['records']:row['intero_drive']=0.
    train_after=fit_radii(data['episodes'])
    assert train_before.keys()==train_after.keys()
    assert all(np.array_equal(v,train_after[k]) for k,v in train_before.items())


def test_independent_r13_model_random_interior_points_and_rectangle_corners():
    data=load_source(); rng=np.random.default_rng(42); comparisons=0
    for condition in ('train-a','train-n1','test-rem'):
        ep=next(e for e in data['episodes'] if e['name']==condition); reference=ep['records'][0]
        p,cfg=ep['p'],ep['cfg']; clock=reference['pre']; point=state(clock)
        lo=np.maximum(0.,point-np.array([.15,.15,.1,.1,.01,.1,.1,.2,.1])); hi=np.minimum(MAX_STATE,point+np.array([.05,.05,.1,.1,.01,.1,.1,.2,.1]))
        u0=np.array([.05,.2,0.,0.,0.,0.]);u1=np.array([40.,25.,.8,.95,1.,1.]); args=(p,cfg,reference['intero_threshold'],reference['intero_gain'],1.)
        pred=envelope((lo,hi),(u0,u1),clock,*args);assert pred is not None
        for i in range(96):
            # Include random binary corners of full independent rectangle and interior states.
            if i<32:
                x=np.where(rng.integers(0,2,len(lo)),lo,hi);u=np.where(rng.integers(0,2,len(u0)),u0,u1)
            else:x=rng.uniform(lo,hi);u=rng.uniform(u0,u1)
            s=deepcopy(clock);s.update(atp=x[:2].tolist(),ado=x[2:4].tolist(),pressure=x[4],da=x[5],ne=x[6],ecb=x[7],cort=x[8]);row=deepcopy(reference)
            row['rpe']=0.;row['inputs'].update(effective_load=u[:2].tolist(),novelty=u[2],ca_mean=u[3]*p['calcium_half_saturation']/(1-u[3]),stress=u[4]);row['intero_drive']=u[5]
            y=flow(s,row,p,cfg);assert y is not None
            assert covers(pred['raw'],state(y)) and covers(pred['full'],state(downstream(y,row)))
            assert pred['gate'][0]-EPS<=gate(y,cfg)<=pred['gate'][1]+EPS
            assert pred['full_gate'][0]-EPS<=gate(downstream(y,row),cfg)<=pred['full_gate'][1]+EPS
            comparisons+=1
    assert comparisons==288


@pytest.mark.parametrize('bad',[float('nan'),-1.,1001.])
def test_invalid_load_bound_rejected(bad):
    ep=load_source()['episodes'][0]; row=ep['records'][0]; x=state(row['pre']);u=sources(row,ep['p']); high=u.copy();high[0]=bad
    with pytest.raises(ValueError):envelope((x,x),(u,high),row['pre'],ep['p'],ep['cfg'],row['intero_threshold'],row['intero_gain'])


def test_uncertain_energy_and_downstream_jump_are_not_guaranteed_open():
    ep=load_source()['episodes'][0]; row=ep['records'][0]; p,cfg=ep['p'],ep['cfg'];x=state(row['pre']);u=sources(row,p);lo=x.copy();hi=x.copy();lo[:2]=.19;hi[:2]=.21
    pred=envelope((lo,hi),(u,u),row['pre'],p,cfg,row['intero_threshold'],row['intero_gain'])
    assert pred['gate_status']=='UNCERTAIN' and pred['gate'][0]==0 and pred['gate'][1]>0
    threshold=row['intero_threshold'];x[4]=.598;u[5]=threshold
    at_threshold=envelope((x,x),(u,u),row['pre'],p,cfg,threshold,row['intero_gain'])
    high=u.copy();high[5]=np.nextafter(threshold,1.)
    at_above=envelope((x,x),(high,high),row['pre'],p,cfg,threshold,row['intero_gain'])
    assert at_above['full'][0][4]-at_threshold['full'][1][4]>.002
    assert at_threshold['full_gate_status']=='OPEN' and at_above['full_gate_status']=='CLOSED'


def test_native_feedback_can_close_gate_before_next_phase_transition():
    r=native_boundary()
    assert r['phase_after']=='awake' and r['raw_gate']>0 and r['full_gate']==0
    assert r['unknown_status']=='UNCERTAIN' and r['unknown_full_gate'][0]==0<r['unknown_full_gate'][1]
    assert r['next_tick_abstained'] and r['observer_plain_hashes_equal']


def test_global_mean_admission_not_all_zone_energy_prerequisite():
    ep=load_source()['episodes'][0]; row=ep['records'][0]; x=state(row['pre']); u=sources(row,ep['p'])
    x[:2]=[.1,.9]
    pred=envelope((x,x),(u,u),row['pre'],ep['p'],ep['cfg'],row['intero_threshold'],row['intero_gain'])
    assert pred['gate_status']=='OPEN' and pred['zone_energy_status']==['CLOSED','OPEN']
    assert pred['allzone_energy_status']=='CLOSED'
