import pytest
from dataclasses import asdict
from ziwago.organism.physiology import PhysiologyConfig
from experiments.knowledge_core_unification.yellow.y584.test_arbitration import fake_state
from experiments.knowledge_core_unification.yellow.y594.predict import predict,choose_challenge

def test_exact_pre_safe_current_crossing_prediction():
    cfg=asdict(PhysiologyConfig());initial=fake_state(60,atp=(.8,)*4,ado=(.1,)*4,loads=(.05,3.,.05,3.));c=choose_challenge(initial,cfg,(1,1,1,1));assert c['zone']==1 and 0<c['imposed_ado']<.75
    actual=fake_state(60,atp=(.8,)*4,ado=(.1,c['imposed_ado'],.1,.1),loads=(.05,3.,.05,3.));r=predict(actual,cfg)
    assert all(r['pre_safe']) and r['conservative_safe']==(True,False,True,True) and r['predicted_local_ado'][1]>.75 and not r['physical_authority'] and not r['global_phase_predicted']
    assert choose_challenge(initial,cfg,(1,0,1,0)) is None
    with pytest.raises(ValueError):predict(fake_state(60,phase='nrem'),cfg)
