from dataclasses import replace
import copy
import pytest
import torch

from ziwago.research.context_inventory import matched
from ziwago.research.sensory_reliability import fit_site_reliability,sensory_view,validate_profile
from ziwago.research.native_continual import capture_training_sequence,score_closed_loop
from ziwago.organism.trainer_handoff import data_sha256


def fixture(seed):
    from tools.probes.deep_research_v_sensory import frame_panel,make_sensory_core
    token_ids,_,position,groups=frame_panel(seed);core=make_sensory_core(seed,token_ids)
    prompts=tuple((a.sequence.prompt,b.sequence.prompt) for a,b in matched(groups['train1',0],groups['train1',1]))
    before=data_sha256(core.export_runtime_state())
    profile,sha=fit_site_reliability(core,prompts)
    assert data_sha256(core.export_runtime_state())==before
    core.research_sensory_profile=profile;core.research_sensory_profile_sha256=sha
    return core,groups,position,prompts


@pytest.mark.parametrize('seed',[67,68,69])
def test_calibrated_site_moves_with_input_frame_not_fixed_slot(seed):
    core,groups,pos,prompts=fixture(seed);p=core.research_sensory_profile
    assert p['mask'].tolist()==[i!=pos for i in range(4)]
    assert p['ratio'][pos]<1e-10
    assert all(float(p['ratio'][i])>.99 for i in range(4) if i!=pos)
    assert p['pair_count']==44
    a,b=list(matched(groups['reserve',0],groups['reserve',2]))[0]
    with core.evaluation_context():
        _,x,_,_=sensory_view(core,a.sequence.prompt,'sensory_reliability')
        _,y,_,_=sensory_view(core,b.sequence.prompt,'sensory_reliability')
        assert x==y and len(x)==3
        _,u,_,_=sensory_view(core,b.sequence.prompt,'sensory_unit')
        assert len(u)==4
        with pytest.raises(ValueError,match='length'):
            sensory_view(core,' '.join(b.sequence.prompt.split()[:-1]),'sensory_reliability')


def test_profile_pin_alignment_and_readonly_guard():
    core,groups,_,prompts=fixture(67)
    p=core.research_sensory_profile;sha=core.research_sensory_profile_sha256
    changed=copy.deepcopy(p);changed['mask'].logical_not_()
    with pytest.raises(ValueError):validate_profile(changed,sha)
    with pytest.raises(ValueError):validate_profile(changed,data_sha256(changed))
    with pytest.raises(ValueError):fit_site_reliability(core,(prompts[0],prompts[0]))
    case=groups['train1',0][0].sequence
    before=data_sha256(core.export_runtime_state())
    with pytest.raises(ValueError,match='read-only'):
        core.pure_neural_generate_response(case.prompt,max_tokens=1,query_preparation_mode='sensory_reliability',release_adaptation=False)
    assert data_sha256(core.export_runtime_state())==before
    with pytest.raises(ValueError,match='research-only'):
        core.train_wave_with_neuromodulator_reward([],query_preparation_mode='sensory_reliability')
    assert data_sha256(core.export_runtime_state())==before


def test_native_physical_equivalence_and_dedup_without_target_injection():
    from tools.probes.deep_research_v_sensory import unique_receipts
    core,groups,_,_=fixture(67)
    a,b=list(matched(groups['train1',0],groups['train1',1]))[0]
    before=data_sha256(core.export_runtime_state())
    x=capture_training_sequence(core,a.sequence,query_preparation_mode='sensory_reliability')
    y=capture_training_sequence(core,b.sequence,query_preparation_mode='sensory_reliability')
    assert x.eventless_positions==y.eventless_positions==0 and torch.equal(x.features,y.features)
    assert x.prefill_sha256==y.prefill_sha256
    kept,count=unique_receipts((a,b),(x,y),{})
    assert kept==[x] and count==1
    with pytest.raises(RuntimeError,match='distinct'):
        unique_receipts((a,replace(b,operation='swap')),(x,y),{})
    u=capture_training_sequence(core,a.sequence,query_preparation_mode='sensory_unit')
    v=capture_training_sequence(core,b.sequence,query_preparation_mode='sensory_unit')
    assert not torch.equal(u.features,v.features)
    assert data_sha256(core.export_runtime_state())==before
    c,d=list(matched(groups['reserve',0],groups['reserve',2]))[0]
    r=score_closed_loop(core,[c.sequence,d.sequence],query_preparation_mode='sensory_reliability')
    a1,a2=[row['research_sensory_reliability'] for row in r['rows']]
    assert a1['chosen_pole_sha256']==a2['chosen_pole_sha256']
    assert a1['decoder_logit_path'] is False
    assert r['physical_ticks']>0 and data_sha256(core.export_runtime_state())==before


def test_unit_control_matches_existing_angle_path_physical_features():
    core,groups,_,_=fixture(68)
    case=groups['train1',0][0].sequence
    a=capture_training_sequence(core,case,query_preparation_mode='angle_control')
    b=capture_training_sequence(core,case,query_preparation_mode='sensory_unit')
    assert torch.allclose(a.features,b.features,rtol=1e-6,atol=1e-7)
    assert a.physical_ticks==b.physical_ticks
