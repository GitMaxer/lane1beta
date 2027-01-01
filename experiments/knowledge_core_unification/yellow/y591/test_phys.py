import math,copy
import pytest
from dataclasses import asdict
from ziwago.organism.physiology import PhysiologyConfig
from experiments.knowledge_core_unification.yellow.y584.test_arbitration import fake_state
from experiments.knowledge_core_unification.yellow.y584.resources import stamp
from experiments.knowledge_core_unification.yellow.y591.phys import pools,classify,thresholds,observed_envelope


def test_exact_chemical_relaxation_and_mutation_refusal():
    cfg=asdict(PhysiologyConfig());loads=(.05,1.,2.,3.);e=(.99,.8,.2,.3);a=(.01,.2,.8,.7);pre=fake_state(10,atp=e,ado=a,loads=loads)
    E=[];A=[];r=1/cfg['atp_recovery_tau_ms'];c=1/cfg['ado_clearance_tau_ms']
    for x,y,L in zip(e,a,loads):
        u=r+cfg['atp_burn_per_ms']*L;v=c+cfg['ado_production_per_ms']*L
        E.append(x+(r/u-x)*(-math.expm1(-u)));A.append(y+((v-c)/v-y)*(-math.expm1(-v)))
    post=fake_state(11,atp=E,ado=A,applied=loads);assert pools(pre,post,1.,cfg)<4e-15
    bad=copy.deepcopy(post);bad['atp'][0]+=.001;bad=stamp({k:v for k,v in bad.items() if k!='sha'})
    with pytest.raises(ValueError):pools(pre,bad,1.,cfg)
    with pytest.raises(ValueError):pools(pre,post,2.,cfg)
    t=thresholds(cfg);assert t['atp_constant_load_threshold']==pytest.approx(2.5) and t['ado_constant_load_threshold']==pytest.approx(1.25)

def test_first_relevant_local_crossing():
    a=dict(tick=40,phase='awake',atp=[.2,.9,.9,.9],ado=[.8,.1,.1,.1],global_ado=.4)
    assert classify(a,(0,1,1,0))=='continue';assert classify(a,(1,1,0,0))=='natural_needed_zone_block'
    assert classify(dict(a,global_ado=.76),(1,1,0,0))=='natural_global_refusal'
    assert classify(dict(a,phase='nrem'),(1,1,0,0))=='natural_sleep_boundary'
    assert classify(dict(a,atp=[.1]*4),(1,1,0,0))=='natural_global_refusal'


def test_observed_envelope_not_future():
    cfg=asdict(PhysiologyConfig());ini=dict(phase='awake',atp=[.95]*4,ado=[.05]*4);r=observed_envelope(ini,[.1,1.,2.,3.],1024,cfg)
    assert r['retrospective_only'] and r['atp_lower']==sorted(r['atp_lower'],reverse=True) and r['ado_upper']==sorted(r['ado_upper'])
    with pytest.raises(ValueError):observed_envelope(ini,[.1,1.,2.,-3.],1024,cfg)
